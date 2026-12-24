"""Unit test for the #2819 polar-heat plotter's metric and rendering."""
from __future__ import annotations

import importlib.util
import os

import numpy as np

_PLOT = os.path.join(
    os.path.dirname(__file__), "..", "..", "scripts", "plot",
    "plot_latlon_polar_heat_band_limit.py")


def _load():
    spec = importlib.util.spec_from_file_location("_plot_i2819", _PLOT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_above_cutoff_amplitude_and_plot(tmp_path):
    mod = _load()
    n = 96
    lon = 2 * np.pi * np.arange(n) / n
    T = np.zeros((2, n, 1))
    T[1, :, 0] = 3.0 * np.cos(2 * lon) + 0.5 * np.cos(30 * lon)
    mask = np.zeros((2, n // 2 + 1))
    mask[:, :25] = 1.0                       # keep k <= 24
    assert abs(mod.above_cutoff(T, mask, 1, 0) - 0.5) < 1e-12
    mask[:, :31] = 1.0                       # 30 now kept
    assert mod.above_cutoff(T, mask, 1, 0) < 1e-12
    T[1, :, 0] = np.cos(48 * lon)            # Nyquist: amplitude 1, not 2
    assert abs(mod.above_cutoff(T, mask, 1, 0) - 1.0) < 1e-12
    ser = np.full((3, 2), 1e-3)
    npz = tmp_path / "a.npz"
    np.savez(npz, dt=450.0, heat_on=ser, heat_off=ser * 1e-10)
    png = tmp_path / "f.png"
    mod.main(["--plot", str(npz), "--labels", "x", "--png", str(png)])
    assert png.stat().st_size > 0
