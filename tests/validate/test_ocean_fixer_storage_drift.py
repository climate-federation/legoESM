"""Controls for the fixer drift probe: known content, known sign statistics."""

import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "ocean_fixer_storage_drift",
    Path(__file__).resolve().parents[2] / "scripts/validate/ocean_fixer_storage_drift.py")
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


def test_content_of_a_uniform_tracer_is_tracer_times_volume():
    eta, H = np.full((2, 3), 1.0), np.full((2, 3), 99.0)
    x = np.full((2, 3, 4), 5.0, np.float32)
    w = np.array([[1.0, 2.0, 0.0], [3.0, 0.0, 4.0]])
    got = probe.content(eta, H, x, np.full(4, 25.0), 100.0, w)
    np.testing.assert_allclose(got, 5.0 * 100.0 * w.sum(), rtol=1e-14)


def test_sign_stats_separate_a_bias_from_noise():
    bias, noise = probe.sign_stats([2.0, 2.0, 2.0, 2.0]), probe.sign_stats([2.0, -2.0, 2.0, -2.0])
    assert bias["same_sign"] == 1.0 and bias["coherence"] == 1.0
    assert noise["same_sign"] == 0.5 and noise["coherence"] == 0.0
    assert bias["rms"] == noise["rms"] == 2.0


def test_plot_accepts_a_run_without_fixer_calls(tmp_path):
    series = np.arange(12.0).reshape(3, 4)
    for name, err in (("on", np.ones((2, 3))), ("off", np.empty((0, 3)))):
        np.savez(tmp_path / name, err=err, series=series, area=1.0, dt=600.0, mode="mixed")
    probe.main(["plot", "--main", str(tmp_path / "off.npz"), "--fix", str(tmp_path / "on.npz"),
                "--out", str(tmp_path / "f.png")])
    assert (tmp_path / "f.png").stat().st_size > 0
