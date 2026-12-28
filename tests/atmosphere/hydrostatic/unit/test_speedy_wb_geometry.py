"""WB geometry is preserved exactly when promoted for SPEEDY operators."""
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.grids.vertical import create_sigma_coordinate


@pytest.mark.parametrize('dtype', [jnp.float32, jnp.float64])
def test_native_wb_midpoints_and_thicknesses_are_preserved(dtype):
    grid = create_gaussian_grid(3)
    sigma = create_sigma_coordinate(32, dtype=dtype)
    ops = sp.speedy_operators(grid, sigma, sp.SpeedyDycoreConfig())
    for actual, expected in [(ops.hsg, sigma.sigma_half),
                             (ops.fsg, sigma.sigma_full), (ops.dhs, sigma.dsigma)]:
        np.testing.assert_array_equal(actual, np.asarray(expected, np.float64))
    # A real geometry mismatch still fails under both storage dtypes.
    with pytest.raises(ValueError, match='midpoints'):
        sp.speedy_operators(grid, sigma._replace(
            sigma_full=sigma.sigma_full.at[3].add(1e-3)), sp.SpeedyDycoreConfig())
    with pytest.raises(ValueError, match='thicknesses'):
        sp.speedy_operators(grid, sigma._replace(
            dsigma=sigma.dsigma.at[3].add(1e-3)), sp.SpeedyDycoreConfig())
    if dtype == jnp.float32:
        # The old guard demonstrably rejects this SAME coordinate because
        # its arithmetic was silently changed to fp64 before comparison.
        h64 = np.asarray(sigma.sigma_half, np.float64)
        f64 = np.asarray(sigma.sigma_full, np.float64)
        assert not np.allclose(f64, .5*(h64[1:]+h64[:-1]), rtol=0, atol=1e-12)
