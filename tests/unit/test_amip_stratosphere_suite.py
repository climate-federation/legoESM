"""Known-answer tests for the AMIP stratosphere suite's diagnostic functions."""
import importlib.util
import pathlib

import numpy as np
import pytest

from legoesm import constants

_P = pathlib.Path(__file__).resolve().parents[2] / "scripts/validate/amip_bias/amip_stratosphere_suite.py"
_spec = importlib.util.spec_from_file_location("amip_stratosphere_suite", _P)
ass = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ass)

PLEV19 = np.array([100000, 92500, 85000, 70000, 60000, 50000, 40000, 30000, 25000, 20000,
                   15000, 10000, 7000, 5000, 3000, 2000, 1000, 500], float)


def _two_layer_profile(p, t_sfc=288.0, gamma_k_km=6.5, p_trop=20000.0, t_strat_slope=0.0):
    """Constant lapse rate up to p_trop, then isothermal (or warming) above."""
    T = t_sfc * (p / 1e5) ** (constants.R_d * gamma_k_km * 1e-3 / constants.g)
    Tt = t_sfc * (p_trop / 1e5) ** (constants.R_d * gamma_k_km * 1e-3 / constants.g)
    return np.where(p >= p_trop, T, Tt + t_strat_slope * np.log(p_trop / p))


def test_wmo_tropopause_finds_the_kink():
    p = np.geomspace(100000, 1000, 80)
    T = _two_layer_profile(p, p_trop=20000.0)
    pt = ass.wmo_tropopause(T, p)
    assert pt == pytest.approx(20000.0, rel=0.05)
    # no inversion and a steady 6.5 K/km everywhere: no tropopause
    assert np.isnan(ass.wmo_tropopause(_two_layer_profile(p, p_trop=500.0), p))


def test_wmo_tropopause_ignores_shallow_stable_layer_below_500hPa():
    p = np.geomspace(100000, 1000, 80)
    T = _two_layer_profile(p, p_trop=15000.0)
    T = np.where((p < 80000) & (p > 70000), T[np.argmin(np.abs(p - 80000))], T)   # isothermal layer at 750 hPa
    assert ass.wmo_tropopause(T, p) == pytest.approx(15000.0, rel=0.06)


def test_cold_point_parabolic_refinement():
    p = np.geomspace(30000, 3000, 40)
    T = 190.0 + 40.0 * (np.log(p) - np.log(9000.0)) ** 2
    Tc, pc = ass.cold_point(T, p)
    assert Tc == pytest.approx(190.0, abs=0.05)
    assert pc == pytest.approx(9000.0, rel=0.02)


def test_annual_harmonic_amplitude_and_phase():
    m = np.arange(12)
    x = 3.0 + 2.0 * np.cos(2 * np.pi * (m - 4.5) / 12.0)
    amp, ph = ass.annual_harmonic(x)
    assert amp == pytest.approx(2.0, rel=1e-10)
    assert ph == pytest.approx(4.5, abs=1e-10)


def test_ozone_column_du_uniform_layer():
    # a uniform vmr between 0 and 1000 hPa: column = vmr * p / (g M_dry) mol/m2
    p = np.linspace(100.0, 100000.0, 400)
    vmr = np.full(p.size, 1e-6)
    du = ass.ozone_column_du(vmr, p)
    expect = 1e-6 * (100000.0 - 100.0) / (constants.g * constants.M_dry) / ass.DU_MOL_M2
    assert du == pytest.approx(expect, rel=1e-6)
    assert 1 / ass.DU_MOL_M2 == pytest.approx(2241.4, rel=1e-3)   # 1 mol/m2 = 2241 DU (2.687e20 molecules/m2 per DU)


def test_interp_columns_recovers_log_linear_profile():
    pm = np.geomspace(300.0, 100000.0, 32)[None, :].repeat(3, 0) * np.array([[1.0], [0.98], [1.01]])
    f = np.log(pm) * 2.0 + 1.0
    targets = np.array([70000.0, 10000.0, 5000.0])
    out = ass.interp_columns(f, pm, targets)
    np.testing.assert_allclose(out, np.broadcast_to(np.log(targets) * 2.0 + 1.0, out.shape), rtol=1e-12)
    assert np.isnan(ass.interp_columns(f, pm, np.array([100.0]))).all()     # above the column top


def test_band_stats_eddy_covariance():
    rng = np.random.default_rng(0)
    lat = np.concatenate([np.full(500, 10.0), np.full(500, 50.0)])
    area = np.ones(1000)
    v = rng.normal(size=(1000, 2))
    T = 3.0 * v + 250.0                         # perfectly correlated eddies
    out = ass.band_stats(lat, area, {"v": v, "T": T}, np.array([0.0, 30.0, 60.0]), [("v", "T")])
    var = np.array([[v[:500, k].var(), v[500:, k].var()] for k in range(2)])
    np.testing.assert_allclose(out["v*T"], 3.0 * var, rtol=1e-10)
    np.testing.assert_allclose(out["T"].mean(), 250.0 + 3.0 * v.mean(), atol=0.2)


def test_residual_circulation_known_answer():
    """theta = theta0 (p/p0)^-c (theta_p = -c theta / p) and [v'theta'] = -beta c theta with [v] = 0 give
    [v'theta']/theta_p = beta p, so v* = -beta exactly (a power-law theta is exact for the log-log theta_p)."""
    p = np.linspace(10000.0, 100000.0, 40)
    lat = np.linspace(-80, 80, 33)
    c, beta = 0.5 * constants.kappa, 0.2       # -, m s-1
    theta = (400.0 * (p / 1e5) ** -c)[:, None] * np.ones_like(lat)[None, :]
    exner = (constants.p_ref / p[:, None]) ** constants.kappa
    T = theta / exner
    vT = -beta * c * theta / exner               # so that v'theta' = -beta c theta
    vs, psi, ws = ass.residual_circulation(np.zeros_like(T), vT, T, p, lat)
    np.testing.assert_allclose(vs, -beta, rtol=1e-9)
    # no eddies: v* equals the Eulerian mean
    v = np.full_like(T, 0.3)
    vs0, _, _ = ass.residual_circulation(v, np.zeros_like(T), T, p, lat)
    np.testing.assert_allclose(vs0, v, rtol=1e-12)
    # reversing the level order gives the same field
    vs_r, _, _ = ass.residual_circulation(np.zeros_like(T)[::-1], vT[::-1], T[::-1], p[::-1], lat)
    np.testing.assert_allclose(vs_r[::-1], vs, rtol=1e-10)


def test_zero_crossing_month():
    order = [6, 7, 8, 9, 10, 11, 0, 1]                 # Jul..Feb
    u = np.array([40, 50, 40, 20, 10, -5, -10, -10.0])  # crosses between Nov and Dec
    m = ass.zero_crossing_month(u, order)
    assert 11.0 < m < 12.0
    assert ass.zero_crossing_month(np.ones(8), order) is None


def test_cli_rejects_unknown_section(tmp_path):
    with pytest.raises(SystemExit):
        ass.main(["--run", str(tmp_path), "--out", str(tmp_path / "o"), "--sections", "bogus"])


def test_regrid_lat_logp_exact_for_log_linear_field():
    lat_s = np.linspace(-90, 90, 19)
    p_s = np.array([100000.0, 50000.0, 10000.0, 1000.0])
    f = 3.0 * np.log(p_s)[:, None] + 0.1 * lat_s[None, :]
    lat_d = np.linspace(-80, 80, 9)
    p_d = np.array([70000.0, 20000.0, 2000.0])
    g = ass.regrid_lat_logp(f, lat_s, p_s, lat_d, p_d)
    assert g.shape == (3, 9)
    np.testing.assert_allclose(g, 3.0 * np.log(p_d)[:, None] + 0.1 * lat_d[None, :], rtol=1e-12)


def test_regrid_lat_logp_nan_outside_source_range():
    lat_s = np.array([-10.0, 0.0, 10.0])
    p_s = np.array([50000.0, 10000.0])
    g = ass.regrid_lat_logp(np.ones((2, 3)), lat_s, p_s, np.array([0.0, 20.0]), np.array([100000.0, 20000.0]))
    assert np.isnan(g[0]).all() and np.isnan(g[:, 1]).all() and g[1, 0] == 1.0


def test_composition_section_registered():
    assert "composition" in ass.SECTIONS and callable(ass.sec_composition)


def test_moisture_split_is_exact_and_attributes_temperature():
    p = np.array([30000.0, 20000.0])
    te = np.array([[230.0], [215.0]])
    tm = te + 2.0
    from legoesm.thermo import saturation_mixing_ratio_ice
    qe = 0.6 * np.asarray(saturation_mixing_ratio_ice(te, p[:, None]))
    qm = 0.6 * np.asarray(saturation_mixing_ratio_ice(tm, p[:, None]))   # same RH, warmer: all temperature
    tot, tp, rp = ass.moisture_split(qm, qe, tm, te, p)
    np.testing.assert_allclose(tot, tp + rp, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rp, 0.0, atol=1e-9)
    assert (tp > 0).all()
    tot2, tp2, rp2 = ass.moisture_split(1.3 * qe, qe, te, te, p)              # same T, moister: all RH
    np.testing.assert_allclose(tp2, 0.0, atol=1e-12)
    np.testing.assert_allclose(rp2, 100 * np.log(1.3), rtol=1e-12)


def test_cache_ok_needs_targets_and_every_key():
    t = np.array([100000.0, 1000.0])
    assert ass.cache_ok(list(ass.CACHE_KEYS), t, t)
    assert not ass.cache_ok(list(ass.CACHE_KEYS), t, np.array([100000.0, 500.0]))
    assert not ass.cache_ok([k for k in ass.CACHE_KEYS if k != "cl"], t, t)   # cache from before the cloud fields
    assert {"cl", "qc", "qi", "snap_u", "snap_vT", "snap_day", "nfin"} <= set(ass.CACHE_KEYS)


def test_total_cloud_fraction_masks_and_refuses_mismatch(tmp_path):
    t = np.array([100000.0, 50000.0])
    C = {"targets": t, "cl": np.zeros((12, 2, 3)), "count": np.full(12, 6.0), "nfin": np.ones((12, 2, 3))}
    assert ass.total_cloud_fraction(tmp_path, C) is None                        # no file: liquid-only panel stays
    nfin = np.ones((12, 2, 3)); nfin[0, 0, 0] = 5 / 6                           # one snapshot below ground
    np.savez(tmp_path / "cloudfrac_total_zonal.npz", cl_total=np.full((12, 2, 3), 0.4), targets=t, count=np.full(12, 6.0), nfin=nfin)
    f = ass.total_cloud_fraction(tmp_path, C)
    assert np.isnan(f[0, 0, 0]) and np.isnan(f).sum() == 1 and np.nanmax(f) == 0.4
    np.savez(tmp_path / "cloudfrac_total_zonal.npz", cl_total=np.full((12, 2, 3), 0.4), targets=t[::-1], count=np.full(12, 6.0), nfin=nfin)
    with pytest.raises(ValueError):
        ass.total_cloud_fraction(tmp_path, C)


# ---- Brewer-Dobson section: synthetic residual circulation with a known mass flux on the tool's own grid ----
BDC_LAT = -88.75 + 2.5 * np.arange(72)
BDC_PLEV = PLEV19                            # the 18 CMOR levels the section uses (1000-5 hPa)
assert BDC_PLEV.size == 18 and BDC_PLEV.min() == 500.0
BDC_PSI0, BDC_C = 3.0e9, 0.3


def _bdc_F(lat):
    phi = np.deg2rad(lat)
    return np.cos(phi) ** 2 * (np.sin(phi) + BDC_C)


def _bdc_synthetic(G, dG, a, eddy=True):
    """psi* = PSI0 G(p) F(lat), isothermal-in-p T, [v'T'] = 5 sin(2 lat) (p/100 hPa)^a; returns the Eulerian
    [v] = v* + d/dp([v'theta']/theta_p), [v'T'], [T] (the eddy part analytic: psi_e = -[v'T'] p / (kappa T))."""
    phi = np.deg2rad(BDC_LAT)[None, :]
    pp = BDC_PLEV[:, None]
    vstar = constants.g * BDC_PSI0 * dG(pp) * _bdc_F(BDC_LAT)[None, :] / (2 * np.pi * constants.R_earth * np.cos(phi))
    T = (200.0 + 20.0 * np.cos(phi) ** 2) * np.ones_like(pp)
    vT0 = 5.0 * np.sin(2 * phi)
    vT = vT0 * (pp / 1e4) ** a
    dpsie = -vT0 * (a + 1) * (pp / 1e4) ** a / (constants.kappa * T)
    return vstar + dpsie, (vT if eddy else np.zeros_like(vT)), T


_BDC_SN = np.degrees(np.arcsin((-2 * BDC_C + np.sqrt(4 * BDC_C ** 2 + 12)) / 6))    # dF/dlat = 0: 29.07 N
_BDC_SS = np.degrees(np.arcsin((-2 * BDC_C - np.sqrt(4 * BDC_C ** 2 + 12)) / 6))    # 43.31 S
_BDC_PROFILES = {"lnp": (lambda p: np.log(p / 500.0), lambda p: 1.0 / p),
                 "linear": (lambda p: (p - 500.0) / 1e4, lambda p: np.ones_like(p) / 1e4)}


@pytest.mark.parametrize("prof,a", [("lnp", 0.5), ("lnp", 0.0), ("linear", 0.5), ("linear", 0.0), ("linear", 1.0)])
def test_bdc_recovers_synthetic_mass_flux_and_turnaround(prof, a):
    G, dG = _BDC_PROFILES[prof]
    v, vT, T = _bdc_synthetic(G, dG, a)
    _, psi, w = ass.residual_circulation(v, vT, T, BDC_PLEV, BDC_LAT)
    for pl in ass.BDC_FLUX_LEVELS_PA:
        k = int(np.flatnonzero(BDC_PLEV == pl)[0])
        s, n = ass.turnaround_latitudes(w[k], BDC_LAT)
        exact = BDC_PSI0 * G(pl) * (_bdc_F(_BDC_SN) - _bdc_F(_BDC_SS))
        assert ass.upward_mass_flux(w[k], BDC_LAT, pl, s, n) == pytest.approx(exact, rel=0.02)
        assert abs(s - _BDC_SS) < 2.5 and abs(n - _BDC_SN) < 2.5
    # dropping the eddy term from the tool's input (the Eulerian [v] still carries it) must be clearly wrong
    _, _, w0 = ass.residual_circulation(v, np.zeros_like(vT), T, BDC_PLEV, BDC_LAT)
    k = int(np.flatnonzero(BDC_PLEV == 7000.0)[0])
    s0, n0 = ass.turnaround_latitudes(w0[k], BDC_LAT)
    bad = ass.upward_mass_flux(w0[k], BDC_LAT, 7000.0, s0, n0)
    exact = BDC_PSI0 * G(7000.0) * (_bdc_F(_BDC_SN) - _bdc_F(_BDC_SS))
    assert not (abs(bad / exact - 1) < 0.2)          # NaN (no upwelling found) also counts as wrong


def test_bdc_mass_flux_equals_psi_difference():
    """rho0 w* integrated between the turnarounds = psi*(north) - psi*(south) (continuity)."""
    v, vT, T = _bdc_synthetic(*_BDC_PROFILES["lnp"], 0.5)
    _, psi, w = ass.residual_circulation(v, vT, T, BDC_PLEV, BDC_LAT)
    k = int(np.flatnonzero(BDC_PLEV == 7000.0)[0])
    s, n = ass.turnaround_latitudes(w[k], BDC_LAT)
    d = np.interp(n, BDC_LAT, psi[k]) - np.interp(s, BDC_LAT, psi[k])
    assert ass.upward_mass_flux(w[k], BDC_LAT, 7000.0, s, n) == pytest.approx(d, rel=0.01)


def test_turnaround_latitudes_and_nan_cases():
    lat = np.linspace(-89, 89, 179)
    w = np.cos(np.deg2rad(3 * (lat - 5.0)))           # zeros at 35N and 25S
    s, n = ass.turnaround_latitudes(w, lat)
    assert s == pytest.approx(-25.0, abs=0.05) and n == pytest.approx(35.0, abs=0.05)
    assert np.isnan(ass.turnaround_latitudes(-np.ones_like(lat), lat)).all()        # no upwelling
    assert np.isnan(ass.turnaround_latitudes(np.where(lat > 0, np.nan, 1.0), lat)).all()
    assert np.isnan(ass.upward_mass_flux(w, lat, 7000.0, np.nan, 35.0))
    # double-peaked upwelling with a slightly negative equatorial dip (as ERA5 1979 at 70 hPa in Jan, May-Sep):
    # the outer turnarounds are kept, the dip stays inside
    dip = w - 1.1 * np.exp(-(lat / 4.0) ** 2)
    assert (dip[np.abs(lat) < 1] < 0).all()
    s2, n2 = ass.turnaround_latitudes(dip, lat)
    assert s2 == pytest.approx(-25.0, abs=0.05) and n2 == pytest.approx(35.0, abs=0.05)


def test_bdc_mask_propagates_downward_only():
    p = np.array([100000.0, 10000.0, 7000.0, 1000.0])
    d = np.full((2, 4, 3), -1e-3)
    d[1, 1, 2] = -1e-7                                 # one weakly stable point at 100 hPa
    m = ass.bdc_mask(d, p, 1e-5)
    assert m[1, :2, 2].all() and not m[1, 2:, 2].any()   # it and the level below, not the levels above
    assert m.sum() == 2


def test_bdc_section_registered():
    assert "bdc" in ass.SECTIONS and callable(ass.sec_bdc)
    assert ass.BDC_PERIODS["JanFebDec"][1] == "Jan, Feb, Dec 1979"


# ---- Brewer-Dobson section: realistic synthetic case (independent review, 2026-11-27) ----
# Pins a KNOWN BIAS, not a pass.  The synthetic cases above are kind to the tool (isothermal T, psi* logarithmic in
# p).  This case has a tropopause near 100 hPa (6.5 K/km below, +2.5 K/km above, 1.5 km blend), an eddy heat flux
# peaked at 100 hPa, and psi* = 0 at 5 hPa.  On the 18 CMOR levels the tool's tropical upward mass flux is then
# about +2 % high at 70 hPa and about -13 % low at 100 hPa (coarse level spacing across the tropopause).  The test
# fails if the error moves by more than 1 percentage point either way, so any change to the numerics must re-measure.
BDC_REAL_ERR_PCT = {7000.0: 2.2547, 10000.0: -13.1018}     # measured with the tool as of 2026-11-27
BDC_REAL_BAND_PCT = 1.0


def _bdc_realistic(eddy=True):
    p0, kap, H = constants.p_ref, constants.kappa, ass.LOGP_SCALE_HEIGHT_M
    phi = np.deg2rad(BDC_LAT)[None, :]
    pp = BDC_PLEV[:, None]

    def T_of(p, ph):
        z = H * np.log(p0 / p) / 1e3
        return 300.0 - 6.5 * z + 9.0 * 1.5 * np.logaddexp(0, (z - 16.5) / 1.5) - 25 * np.sin(ph) ** 2

    def vT_of(p, ph):
        return 6.0 * np.sin(2 * ph) * (1 + 0.5 * np.sin(ph)) * np.exp(-(np.log(p / 1e4) / 0.9) ** 2) \
            + 2.0 * np.sin(2 * ph) * np.exp(-(np.log(p / 4e4) / 0.5) ** 2)

    def psie(p, ph):                       # [v'theta'] / theta_p, theta_p by a tiny central difference
        th = lambda q: T_of(q, ph) * (p0 / q) ** kap
        h = p * 1e-6
        return vT_of(p, ph) * (p0 / p) ** kap / ((th(p + h) - th(p - h)) / (2 * h))

    G = lambda p: np.tanh((p - 500.0) / 3000.0) * np.exp(-p / 40000.0)
    dG = lambda p: (G(p + 1e-3) - G(p - 1e-3)) / 2e-3
    vstar = constants.g * 1.2e10 * dG(pp) * _bdc_F(BDC_LAT)[None, :] / (2 * np.pi * constants.R_earth * np.cos(phi))
    dpsie = (psie(pp * (1 + 1e-5), phi) - psie(pp * (1 - 1e-5), phi)) / (2e-5 * pp)
    vT = vT_of(pp, phi)
    return vstar + dpsie, (vT if eddy else np.zeros_like(vT)), T_of(pp, phi), G


def _bdc_realistic_err_pct(eddy=True):
    v, vT, T, G = _bdc_realistic(eddy)
    _, _, w = ass.residual_circulation(v, vT, T, BDC_PLEV, BDC_LAT)
    out = {}
    for pl in BDC_REAL_ERR_PCT:
        k = int(np.flatnonzero(BDC_PLEV == pl)[0])
        s, n = ass.turnaround_latitudes(w[k], BDC_LAT)
        exact = 1.2e10 * G(pl) * (_bdc_F(_BDC_SN) - _bdc_F(_BDC_SS))
        out[pl] = 100 * (ass.upward_mass_flux(w[k], BDC_LAT, pl, s, n) / exact - 1)
    return out


def test_bdc_realistic_case_documents_level_spacing_bias():
    """KNOWN BIAS, NOT A PASS: on a realistic tropopause + eddy profile the tool's tropical upward mass flux is
    ~+2 % at 70 hPa and ~-13 % at 100 hPa against the analytic answer; this pins those measured errors (+-1 pt)."""
    err = _bdc_realistic_err_pct()
    for pl, e0 in BDC_REAL_ERR_PCT.items():
        assert abs(err[pl] - e0) < BDC_REAL_BAND_PCT, (pl, err[pl], e0)
    # the eddy term carries this case: without it the 70 hPa number leaves the band
    err0 = _bdc_realistic_err_pct(eddy=False)
    assert not (abs(err0[7000.0] - BDC_REAL_ERR_PCT[7000.0]) < BDC_REAL_BAND_PCT)


# ------------------------------------------------------------ multi-year ERA5 reference ----
def _write_era5_year(d, year, lat_m, plev, rng):
    """Synthetic ERA5 files of one year in the staged layout: monthly ta/ua/hus/o3 on a 5-deg grid, daily
    T/u/v on the model latitudes (366 days in a leap year)."""
    import pandas as pd
    import xarray as xr
    lat_e = np.arange(-87.5, 90.0, 5.0)
    lon_e = np.arange(0.0, 360.0, 30.0)
    tm = pd.date_range(f"{year}-01-15", periods=12, freq="MS") + pd.Timedelta(days=14)
    base = 200.0 + 60.0 * np.cos(np.deg2rad(lat_e))[None, None, :, None] + 20.0 * np.log(plev / 1e4)[None, :, None, None]
    for fn, v, off in (("ta", "t", 0.0), ("ua", "u", -200.0), ("hus", "q", -199.99), ("o3", "o3", -199.99)):
        a = base + off + rng.normal(scale=0.5, size=(12, plev.size, lat_e.size, lon_e.size))
        if v in ("q", "o3"):
            a = np.abs(a) * 1e-6
        xr.Dataset({v: (("time", "plev", "lat", "lon"), a)}, coords={"time": tm, "plev": plev, "lat": lat_e, "lon": lon_e}
                   ).to_netcdf(d / f"{fn}_mon_{year}.nc")
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    lon_d = np.arange(0.0, 360.0, 45.0)
    for c, v in ((130, "t"), (131, "u"), (132, "v")):
        a = rng.normal(size=(days.size, plev.size, lat_m.size, lon_d.size)) + (250.0 if v == "t" else 0.0)
        xr.Dataset({v: (("time", "plev", "lat", "lon"), a)}, coords={"time": days, "plev": plev, "lat": lat_m, "lon": lon_d}
                   ).to_netcdf(d / f"d{c}_{year}.nc")


def test_year_record_is_the_single_year_reference_and_cache_reproduces_it(tmp_path):
    import types
    rng = np.random.default_rng(3)
    lat_m = np.arange(-75.0, 90.0, 15.0)
    plev = np.array([100000.0, 50000.0, 10000.0, 7000.0, 5000.0, 1000.0])
    targets = plev[1:]
    for y in (1979, 1980):
        _write_era5_year(tmp_path, y, lat_m, plev, rng)
    R = types.SimpleNamespace(lat=lat_m)
    rec = ass.era5_year_record(1979, tmp_path, tmp_path, lat_m, plev, targets)
    # the same readers the 1979 reference uses, called directly
    np.testing.assert_array_equal(rec["T"], ass.avs.era5_zonal_on_plev(R, tmp_path, "ta_mon_1979.nc", "t", 1.0, plev))
    np.testing.assert_array_equal(rec["o3"], ass.avs.era5_zonal_on_plev(R, tmp_path, "o3_mon_1979.nc", "o3", ass.PPMV_PER_KGKG_O3, plev))
    E = ass.era5_daily_zonal(targets, tmp_path, year=1979)
    for k in ass.MY_DAILY:
        np.testing.assert_array_equal(rec[f"d:{k}"], E[k])
    np.testing.assert_array_equal(rec["cold_point"], ass.era5_cold_point(tmp_path / "ta_mon_1979.nc"))
    # through the cache, one year: the mean IS the record, the sd is undefined
    ass.write_year_record(rec, tmp_path / "cache")
    M = ass.era5_multiyear(tmp_path / "cache", [1979], lat_m, plev, targets)
    assert M["years"] == [1979]
    for k in rec:
        if k not in ("year", "lat", "plev", "targets"):
            np.testing.assert_array_equal(M["mean"][k], rec[k])
            assert np.isnan(M["sd"][k]).all()
    # a leap year keeps 365 days: 29 Feb (day index 59) is dropped, 1 Mar follows 28 Feb
    r80 = ass.era5_year_record(1980, tmp_path, tmp_path, lat_m, plev, targets)
    E80 = ass.era5_daily_zonal(targets, tmp_path, year=1980)
    assert E80["u_daily"].shape[0] == 366 and r80["d:u_daily"].shape[0] == 365
    np.testing.assert_array_equal(r80["d:u_daily"][59], E80["u_daily"][60])
    np.testing.assert_array_equal(r80["d:u_daily"][58], E80["u_daily"][58])


def _fake_rec(year, lat, plev, targets, T):
    return {"year": np.array(year), "lat": lat, "plev": plev, "targets": targets, "T": T,
            "cold_point": np.full((12, 2), float(year))}


def test_multiyear_mean_and_spread_on_constructed_years(tmp_path):
    lat = np.array([-45.0, 0.0, 45.0])
    plev = np.array([10000.0, 5000.0])
    base = np.arange(12 * 2 * 3, dtype=float).reshape(12, 2, 3)
    offs = {1979: -1.0, 1980: 0.0, 1981: 4.0}           # mean 1, sample sd sqrt(((-2)^2 + 1 + 9) / 2) = sqrt(7)
    for y, o in offs.items():
        ass.write_year_record(_fake_rec(y, lat, plev, plev, base + o), tmp_path)
    M = ass.era5_multiyear(tmp_path, [1979, 1980, 1981], lat, plev, plev)
    assert M["per_year"]["T"].shape == (3, 12, 2, 3)
    np.testing.assert_allclose(M["mean"]["T"], base + 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(M["sd"]["T"], np.sqrt(7.0), rtol=1e-12)
    np.testing.assert_allclose(M["mean"]["cold_point"], 1980.0)
    # a missing year: no reference (warned), never a silently shorter mean
    assert ass.era5_multiyear(tmp_path, [1979, 1980, 1982], lat, plev, plev) is None
    with pytest.raises(ValueError):                    # a record on other latitudes is refused
        ass.era5_multiyear(tmp_path, [1979], lat + 1.0, plev, plev)
    # headline keys: bias vs the mean, the year-to-year sd and 1979's distance in sd
    S = {}
    ass.my_scalar(S, "x_bias", 5.0, -1.0, [-1.0, 0.0, 4.0])
    assert S["x_bias" + ass.MY + "_mean"] == 4.0 and S["x_bias" + ass.MY + "_n"] == 3
    np.testing.assert_allclose(S["x_bias" + ass.MY + "_sd"], np.sqrt(7.0))
    np.testing.assert_allclose(S["x_bias__era5_1979_z"], -2.0 / np.sqrt(7.0))
    S = {}
    ass.my_scalar(S, "x_era5", None, 3.0, [1.0, None, 3.0])   # a year without a value (e.g. no zero crossing)
    assert S["x_era5" + ass.MY + "_mean"] == 2.0 and S["x_era5" + ass.MY + "_n"] == 2


def test_strict_ref_daily_statistics_are_the_mean_of_the_yearly_ones(monkeypatch):
    def one(targets, root, year):
        n = 366 if year == 1980 else 365
        r = {k: np.full((12, 2, 3), float(year)) for k in ass.MY_DAILY if k != "u_daily"}
        r["u_daily"] = np.full((n, 2, 3), float(year))
        r["u_daily"][ass.FEB29] = -1e9 if n == 366 else r["u_daily"][ass.FEB29]
        r["lat"], r["n_5day"] = np.arange(3.0), np.ones(12)
        assert root == f"R{year}"
        return r
    monkeypatch.setattr(ass, "_era5_daily_one", one)
    monkeypatch.setattr(ass, "STRICT_DAILY_ROOT", "R{year}")
    monkeypatch.setattr(ass.avs, "ERA5_REMAP", ("x", "1979-1981"))
    E = ass.era5_daily_zonal(np.array([1.0, 2.0]))
    assert E["v*T"].mean() == pytest.approx(1980.0) and E["u_daily"].shape[0] == 365
    assert E["u_daily"].min() == pytest.approx(1980.0)                       # 29 Feb of 1980 dropped, not averaged in
    monkeypatch.setattr(ass.avs, "ERA5_REMAP", None)                         # off: the single 1979 read
    assert ass.era5_daily_zonal(np.array([1.0]), "R1979")["v*T"].mean() == pytest.approx(1979.0)
