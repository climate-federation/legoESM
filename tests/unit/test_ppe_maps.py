"""Direct tests for scripts/validate/amip_bias/ppe_maps.py (the instrument).

Known answers: model == observation gives an all-zero bias map and a zero
printed bias; a constant offset is recovered in every region and in the
run-minus-control panel; a constant mesh field bins to that constant in every
covered 5-degree box, a non-finite cell carries no weight, an empty box is NaN.
"""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest

_P = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate"
      / "amip_bias" / "ppe_maps.py")

NLAT, NLON = 36, 72
LAT = np.linspace(-87.5, 87.5, NLAT)
LON = np.linspace(2.5, 357.5, NLON)
REGIONS = ["GLOBAL", "Sc Peru", "SO stormtrack"]


@pytest.fixture(scope="module")
def pm():
    spec = importlib.util.spec_from_file_location("ppe_maps", _P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _field(seed):
    rng = np.random.default_rng(seed)
    return 100.0 + 50.0 * np.cos(np.deg2rad(LAT))[:, None] + rng.normal(0, 5, (NLAT, NLON))


def test_model_equal_obs_gives_zero_bias(pm, tmp_path, capsys):
    f = _field(0)
    png, summary = pm.triplets("synthetic", {"rsut": f}, {"rsut": f.copy()},
                               LAT, LON, REGIONS, tmp_path)
    assert png.exists()
    assert all(summary["rsut"][r] == 0.0 for r in REGIONS)
    out = capsys.readouterr().out
    assert "synthetic rsut bias: GLOBAL +0  Sc Peru +0  SO stormtrack +0" in out


def test_constant_offset_is_recovered(pm, tmp_path):
    o = _field(1)
    o[:3] = np.nan                      # gappy obs: offset must survive the mask
    png, summary = pm.triplets("synthetic", {"tas": o + 2.5},
                               {"tas": o}, LAT, LON, REGIONS, tmp_path)
    for r in REGIONS:
        assert summary["tas"][r] == pytest.approx(2.5, abs=1e-12)


def test_difference_mode_recovers_run_minus_control_and_both_biases(pm, tmp_path):
    o = _field(2)
    ctl, run = o - 4.0, o + 1.0
    png, s = pm.difference("arm", "ctl", {"rlut": run}, {"rlut": ctl},
                           {"rlut": o}, LAT, LON, REGIONS, tmp_path)
    assert png.name == "diff_arm_minus_ctl.png" and png.exists()
    for r in REGIONS:
        assert s["rlut"][r]["ctl_bias"] == pytest.approx(-4.0, abs=1e-12)
        assert s["rlut"][r]["run_bias"] == pytest.approx(1.0, abs=1e-12)
        assert s["rlut"][r]["run_minus_ctl"] == pytest.approx(5.0, abs=1e-12)


def test_area_mean_is_cos_lat_weighted(pm):
    f = np.where(np.abs(LAT)[:, None] < 45.0, 1.0, 0.0) * np.ones((1, NLON))
    w = np.cos(np.deg2rad(LAT))
    want = w[np.abs(LAT) < 45.0].sum() / w.sum()
    assert pm.area_mean(f, LAT, LON) == pytest.approx(want, rel=1e-12)
    assert pm.area_mean(np.full((NLAT, NLON), np.nan), LAT, LON) is None


def _fibonacci_mesh(n):
    i = np.arange(n) + 0.5
    lat = np.rad2deg(np.arcsin(1.0 - 2.0 * i / n))
    lon = (np.rad2deg(np.pi * (1.0 + 5.0 ** 0.5) * i)) % 360.0
    area = np.full(n, 4.0 * np.pi / n) * (1.0 + 0.3 * np.sin(i))   # unequal
    return lat, lon, area


def test_constant_mesh_field_bins_to_the_constant(pm):
    lat, lon, area = _fibonacci_mesh(40962)
    val = np.full(lat.size, 0.37)
    val[::7] = np.nan                    # undefined cells carry no weight
    g = pm.ps.bin_mesh_to_grid(val, lat, lon, area, LAT, LON)
    ok = np.isfinite(g)
    assert ok.mean() > 0.95              # only tiny polar boxes may be empty
    np.testing.assert_allclose(g[ok], 0.37, rtol=1e-12)
    # a box no finite mesh cell reaches is NaN, never 0
    g2 = pm.ps.bin_mesh_to_grid(np.where(lat > 60.0, np.nan, 1.0), lat, lon,
                                area, LAT, LON)
    assert np.all(np.isnan(g2[LAT > 62.5]))
    south = g2[LAT < 57.5]
    np.testing.assert_allclose(south[np.isfinite(south)], 1.0, rtol=1e-12)


def test_mesh_binning_is_area_weighted(pm):
    # two mesh cells in one box: values 1 and 3, areas 3 and 1 -> mean 1.5
    g = pm.ps.bin_mesh_to_grid(np.array([1.0, 3.0]), np.array([1.0, 2.0]),
                               np.array([1.0, 2.0]), np.array([3.0, 1.0]),
                               LAT, LON)
    assert g[NLAT // 2, 0] == pytest.approx(1.5)
    assert np.isfinite(g).sum() == 1


def test_window_mode_reads_the_window_fields(pm, monkeypatch):
    calls = {}

    def fake_window(run, start, end, cadence=None):
        calls["args"] = (run, start, end, cadence)
        f = _field(3)
        return {"rsut": f, "rsutcs": f + 10.0}, [1], LAT, LON, "src"

    def no_monthly(run):
        raise AssertionError("monthly fields read in window mode")

    monkeypatch.setattr(pm.ps, "window_fields", fake_window)
    monkeypatch.setattr(pm.ps, "monthly_fields", no_monthly)
    out, months, lat, lon = pm.model_fields("r", ["rsut", "swcre"],
                                            window=(5, 10), cadence={"rsut": 8})
    assert calls["args"] == ("r", 5, 10, {"rsut": 8}) and months == [1]
    np.testing.assert_allclose(out["swcre"], 10.0)
