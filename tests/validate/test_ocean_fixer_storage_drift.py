"""Controls for the fixer drift probe: known content, known sign statistics."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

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


def _save_run(path, err, **kw):
    np.savez(path, **{"err": err, "series": np.arange(12.0).reshape(3, 4), "area": 1.0,
                      "dt": 300.0, "n": 24, "nlev": 16, "mode": "mixed", **kw})


def _plot(tmp_path):
    probe.main(["plot", "--main", str(tmp_path / "off.npz"), "--fix", str(tmp_path / "on.npz"),
                "--out", str(tmp_path / "f.png")])


def test_plot_accepts_a_run_without_fixer_calls_and_names_the_run(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    titles, real = [], Figure.suptitle
    monkeypatch.setattr(Figure, "suptitle",
                        lambda self, t, **k: (titles.append(t), real(self, t, **k))[1])
    _save_run(tmp_path / "on", np.ones((2, 3)))
    _save_run(tmp_path / "off", np.empty((0, 3)))
    _plot(tmp_path)
    assert (tmp_path / "f.png").stat().st_size > 0
    assert "C24 L16 ocean, dt 300 s, 2 steps" in titles[0]


def test_plot_refuses_runs_of_different_setups(tmp_path):
    _save_run(tmp_path / "on", np.ones((2, 3)))
    _save_run(tmp_path / "off", np.empty((0, 3)), nlev=8)
    with pytest.raises(SystemExit, match="runs differ"):
        _plot(tmp_path)
