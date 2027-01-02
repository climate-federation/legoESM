"""Integration tests for the shallow water model (CDGrid)."""

import jax.numpy as jnp
import pytest

from legoesm.grids.cubed_sphere import create_cubed_sphere
from tests.test_cases.williamson import williamson_test5


class TestWilliamsonTest5:
    """Tests specific to Williamson Test Case 5 (mountain)."""

    @pytest.fixture(scope="class")
    def grid(self):
        return create_cubed_sphere(16)

    def test_mountain_present(self, grid):
        """Mountain topography should be non-zero."""
        state = williamson_test5(grid)
        assert float(jnp.max(state.h_s.data)) > 0

    def test_mountain_peak(self, grid):
        """Mountain peak should be approximately 2000m."""
        state = williamson_test5(grid)
        peak = float(jnp.max(state.h_s.data))
        assert 1500 < peak < 2100, f"Mountain peak: {peak:.0f}m"
