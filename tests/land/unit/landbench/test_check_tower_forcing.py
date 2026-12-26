import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/validate/landbench"))
import check_tower_forcing as ct  # noqa: E402


@pytest.mark.parametrize("late", [-2, 0, 3])
def test_best_step_lag_sign(late):
    ref = np.random.default_rng(0).normal(size=5000)
    obs = np.roll(ref, late)
    obs[::7] = np.nan
    k, r = ct.best_step_lag(obs, ref)
    assert k == late and r == pytest.approx(1)


def test_best_step_lag_needs_enough_data():
    ref = np.random.default_rng(0).normal(size=5000)
    assert np.isnan(ct.best_step_lag(np.where(np.arange(5000) < 100, ref, np.nan), ref)[1])
    assert np.isnan(ct.best_step_lag(ref, np.zeros(5000))[1])  # a flat reference judges nothing
