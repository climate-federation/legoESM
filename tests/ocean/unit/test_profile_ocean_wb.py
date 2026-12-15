"""Controls for the profiling instrument; no ocean integration needed."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("profile_wb", Path(__file__).resolve().parents[3] / "scripts/bench/profile_ocean_wb.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def test_compare_detects_nonzero_gradient_error():
    result = M.compare_values(np.array([2., -4.]), np.array([3., -4.]))
    assert result == {"finite": True, "max_abs": 1., "max_rel": .5}
    assert M.compare_values([2.], [2.])["max_abs"] == 0
    assert not M.compare_values([2.], [np.nan])["finite"]


def test_timer_synchronizes_and_preserves_nonzero_result():
    import jax.numpy as jnp
    result, duration = M.timed(lambda: jnp.dot(jnp.array([2., 3.]), jnp.array([4., 5.])))
    assert float(result) == 23
    assert duration > 0


def test_array_equality_control_rejects_changed_output():
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(np.array([2.]), np.array([2.1]))
