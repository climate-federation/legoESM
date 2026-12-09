"""Known-answer tests for the damping suite's metrics (noise fraction, spectra helpers, stationary waves)."""
import importlib.util
import pathlib

import numpy as np
import pytest

_P = pathlib.Path(__file__).resolve().parents[2] / "scripts/validate/amip_bias/amip_damping_suite.py"
_spec = importlib.util.spec_from_file_location("amip_damping_suite", _P)
ads = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ads)

LAT = np.linspace(-88.75, 88.75, 72)
LON = np.arange(144) * 2.5


@pytest.fixture(scope="module")
def mesh():
    import jax
    jax.config.update("jax_enable_x64", True)
    from legoesm.grids.voronoi import create_voronoi_mesh
    return create_voronoi_mesh(4)


def test_noise_fraction_known_answers(mesh):
    c = ads.synthetic_controls(mesh)
    assert c["wave_l2 (expect ~0)"]["F"] < 0.01
    assert c["wave_l10 (expect ~0)"]["F"] < 0.05
    assert c["cell_noise (expect ~1)"]["F"] == pytest.approx(1.0, abs=0.1)
    assert c["mix_0.3_noise (expect ~0.30)"]["F"] == pytest.approx(0.3, abs=0.05)
    assert c["mix_0.1_noise (expect ~0.10)"]["F"] == pytest.approx(0.1, abs=0.04)
    # a sharp but smooth bump (sigma = 2 cell widths) is not scored as noise
    assert c["gauss_bump_sigma_2dx (sharp smooth)"]["F"] < 0.2
    # the existing structure-function instrument separates the same limits
    assert c["wave_l2 (expect ~0)"]["structure_exponent"] > 1.5
    assert c["cell_noise (expect ~1)"]["structure_exponent"] < 0.3


def test_noise_fraction_masks_nan_cells(mesh):
    con, n = ads.neighbour_table(mesh)
    area = np.asarray(mesh.areaCell)
    f = np.random.default_rng(1).standard_normal(area.size)
    g = f.copy()
    g[:20] = np.nan
    r = ads.grid_residual(g, con, n)
    assert np.isnan(r[:20]).all()
    assert np.isfinite(ads.noise_fraction(g, con, n, area))
    with pytest.raises(SystemExit):
        ads.noise_fraction(np.full(area.size, np.nan), con, n, area)


def test_operator_checks_sign_and_scale(mesh):
    o = ads.operator_checks(mesh)
    assert o["div_slope"] == pytest.approx(1.0, abs=0.05)
    assert o["vort_slope"] == pytest.approx(1.0, abs=0.05)
    assert o["div_corr"] > 0.99 and o["vort_corr"] > 0.99


def test_stationary_stats_identity_and_scaling():
    rng = np.random.default_rng(0)
    o = rng.normal(size=(72, 144)) + 5000.0 + np.cos(np.deg2rad(LAT))[:, None] * 300
    st = ads.stationary_stats(o, o, LAT)
    for h in ("NH", "SH"):
        assert st[h] == pytest.approx((1.0, 1.0), abs=1e-12)
    # doubling the eddies doubles the amplitude ratio; a zonal-mean offset changes nothing
    eddy = o - o.mean(-1, keepdims=True)
    m = o.mean(-1, keepdims=True) + 2 * eddy + 40.0 * np.sin(np.deg2rad(LAT))[:, None]
    st = ads.stationary_stats(m, o, LAT)
    for h in ("NH", "SH"):
        assert st[h] == pytest.approx((1.0, 2.0), rel=1e-10)
    st = ads.stationary_stats(-o, o, LAT)
    assert st["NH"][0] == pytest.approx(-1.0, abs=1e-12)


def test_spectrum_helpers_on_power_laws():
    n = np.arange(0, 107)
    e = np.where(n > 0, n.astype(float) ** -3.0, 0.0)
    assert ads.loglog_slope(n, e, 45, 89) == pytest.approx(-3.0, abs=1e-10)
    # model loses energy as exp(-n/30): ratio < 0.5 first at n > 30 ln 2 = 20.8
    m = e * np.exp(-n / 30.0)
    assert ads.effective_n(n, m, e) == 21
    assert ads.effective_n(n, e, e) is None
    assert ads.band_ratio(n, 2 * e, e) == pytest.approx(2.0, rel=1e-12)


def test_snapshot_days_and_parser(tmp_path):
    assert ads.snapshot_days(None, 30, 360) == list(range(35, 361, 5))
    with pytest.raises(SystemExit):
        ads.snapshot_days(tmp_path, 30, 40)
    a = ads.build_parser().parse_args(["--run", "x", "--out", "y", "--cache", "c.npz"])
    assert (a.spinup_days, a.last_day, a.spectral_nmax) == (30, 360, 106)
    with pytest.raises(SystemExit):
        ads.main(["--ref-only"])


def test_reading_classes(capsys):
    base = {k: 0.5 for k in ads.COLLECT_KEYS}
    base.update({k: False for k in ads.COLLECT_KEYS if k.endswith("upturn")})
    base["F_omega500_era5_mesh_mean"] = 0.4
    main, pert = dict(base), dict(base)
    pert["F_omega500_model_mean"] = 0.48            # noise 0.02
    toward, away, within = dict(base), dict(base), dict(base)
    toward["F_omega500_model_mean"] = 0.45          # dist 0.10 -> 0.05
    away["F_omega500_model_mean"] = 0.6             # dist 0.10 -> 0.20
    within["F_omega500_model_mean"] = 0.51          # dist 0.10 -> 0.11
    ads.reading({"main": main, "pert": pert, "a": toward, "b": away, "c": within})
    out = capsys.readouterr().out.split("\n")
    lines = [ln for ln in out if "F_omega500_model_mean" in ln]
    assert lines[0].endswith("toward") and lines[1].endswith("away") and lines[2].endswith("within")
    assert ads._dist("stwave_JJA_NH_corr", 0.7, None) == pytest.approx(0.3)
    assert ads._dist("stwave_JJA_NH_amp_ratio", 2.0, None) == pytest.approx(np.log(2.0))
