import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/validate/landbench"))
import check_precip_forcing as cp  # noqa: E402


def test_box_mean_weights_and_seam():
    lat, lon = np.arange(89.5, -90, -1.0), np.arange(-179.5, 180)
    f = np.arange(180)[:, None] * 10.0 + np.arange(360)
    assert cp.box_mean(f, lat, lon, 10.5, 20.5) == pytest.approx(79 * 10 + 200)      # inside one source cell
    s = np.sin(np.deg2rad([10.125, 10, 9.875]))
    n = (s[0] - s[1]) / (s[0] - s[2])
    assert cp.box_mean(f, lat, lon, 10.0, 180.0) == pytest.approx(10 * (80 - n) + 359 / 2)  # columns 359 and 0


@pytest.mark.parametrize("shift", [-3, 0, 5])
def test_best_lag_recovers_a_known_shift(shift):
    h = np.random.default_rng(0).gamma(0.2, 1.0, (24 * 30, 50))
    c = np.concatenate([np.zeros((1, 50)), np.cumsum(h, 0)])
    d = np.arange(30)
    q = c[np.clip(24 * d + 25 + shift, 0, 720)] - c[np.clip(24 * d + 1 + shift, 0, 720)]
    assert cp.best_lag(h, q)[0] == shift


@pytest.mark.parametrize("label", [0.5, -0.5])
def test_solar_label_offset_sign(label):
    days, lon = pd.date_range("2010-04-15", periods=2), np.array([0.0, 100.0, 250.0])  # equation of time ~ 0
    t = np.arange(48)[:, None] - label + lon / 15  # local solar time at the centre of the hour carrying this label
    sw = np.clip(np.cos((t - 12) * np.pi / 12), 0, None)
    assert cp.solar_label_offset(sw, lon, days) == pytest.approx(label, abs=0.03)


def test_time_check_refuses_months_without_mswep():
    with pytest.raises(ValueError, match="ERA5 itself"):
        cp.time_check("unused", "2022-01")
    with pytest.raises(ValueError, match="ERA5 itself"):
        cp.time_check("unused", "2020-12")
