"""Planted controls for the read-only SFNO observer and pooled bootstrap."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location('round2', Path(__file__).resolve().parents[2]
                                              / 'scripts/validate/sfno_round2_controls.py')
control = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(control)


def test_observer_captures_after_update_without_changing_sum(tmp_path):
    namespace = {'np': np, 'stores': [tmp_path / 'one', tmp_path / 'two']}
    source = ('def toy():\n'
              '    sums = np.zeros((3, 1))\n'
              '    lat_w = np.array([0.5])\n'
              '    for store in stores:\n'
              '        sums += 2\n'
              '        marker = 0\n'
              '    return sums\n')
    exec(compile(source, '<observer-control>', 'exec'), namespace)
    toy = namespace['toy']
    observer = control.SumObserver(toy.__code__, 6)
    baseline = toy()
    sys.settrace(observer)
    try:
        observed = toy()
    finally:
        sys.settrace(None)
    np.testing.assert_array_equal(baseline, observed)
    np.testing.assert_array_equal(np.array(observer.totals).ravel(), [2, 2, 2, 4, 4, 4])
    assert observer.stores == [str(p) for p in namespace['stores']]
    wrong = control.SumObserver(toy.__code__, 5)  # planted observation BEFORE sum
    sys.settrace(wrong)
    try:
        toy()
    finally:
        sys.settrace(None)
    assert not np.array_equal(wrong.totals, observer.totals)


def test_paired_pooled_bootstrap_and_swapped_arm_control():
    a = np.array([[[1.], [1.], [9.]], [[3.], [3.], [27.]]])
    b = a.copy()
    b[:, 1] *= 4
    draws = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    delta, ci = control.paired_bootstrap(a, b, draws)
    np.testing.assert_allclose(delta, [1])
    np.testing.assert_allclose(ci, [[1], [1]])
    reverse, reverse_ci = control.paired_bootstrap(b, a, draws)
    np.testing.assert_allclose(reverse, [-1])
    np.testing.assert_allclose(reverse_ci, [[-1], [-1]])
    b[1, 0] *= 2
    with pytest.raises(ValueError, match='paired support'):
        control.paired_bootstrap(a, b, draws)
    # Unequal support weights must yield pooled RMSE, not mean start RMSE.
    b = a.copy()
    b[1, 1] = 27
    delta, _ = control.paired_bootstrap(a, b, draws)
    np.testing.assert_allclose(delta, [np.sqrt(7) - 1])
    assert not np.isclose(delta[0], 1.0)  # mean per-start RMSE difference


def test_float64_coverage_and_nonzero_missing_cell():
    weights = np.array([0.2, 0.3, 0.5], dtype=np.float32)
    valid = np.ones((3, 7, 2), dtype=bool)
    full = control.coverage_weights(valid, weights)[1]
    np.testing.assert_allclose(full, [1, 1], rtol=0, atol=1e-15)
    valid[1, 2, 1] = False
    after = control.coverage_weights(valid, weights)[1]
    expected = float(weights[1]) / (weights.astype(np.float64).sum() * 7)
    np.testing.assert_allclose(full - after, [0, expected], rtol=1e-14, atol=1e-15)
    assert after[1] < full[1]


def test_content_hash_detects_changed_bytes_and_names(tmp_path):
    (tmp_path / 'chunk').write_bytes(b'baseline')
    initial = control.store_digest(tmp_path)
    (tmp_path / 'chunk').write_bytes(b'violation')
    assert initial != control.store_digest(tmp_path)
    (tmp_path / 'chunk').write_bytes(b'baseline')
    (tmp_path / 'chunk').rename(tmp_path / 'other')
    assert initial != control.store_digest(tmp_path)


def test_coverage_divides_after_float64_accumulation():
    weights = np.array([1.0], dtype=np.float32)
    valid = np.ones((1, 7, 1), dtype=bool)
    valid[0, 0, 0] = False
    existing, double = control.coverage_weights(valid, weights)
    np.testing.assert_array_equal(existing, [6 / 7])
    np.testing.assert_array_equal(double, [6 / 7])
    # The first draft divided in fp32, then averaged coverages, losing bits.
    planted = np.float32(6) / np.float32(7)
    assert float(planted) != existing[0]
    np.testing.assert_array_equal(control.coverage_sums(valid, weights), [[6], [6]])
