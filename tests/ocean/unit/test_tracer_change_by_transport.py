"""``ocean_tendency_common.tracer_change_by_transport``: the flux-form tracer update."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm.ocean.dynamics.ocean_tendency_common import tracer_change_by_transport  # noqa: E402
from legoesm.ocean.vertical import (  # noqa: E402
    compute_layer_thickness,
    create_ocean_z_star,
)


def _case(dtype):
    """1000 columns whose sea level a uniform-salinity transport moved."""
    z = create_ocean_z_star(n_levels=8, H_max=4000.0)
    rng = np.random.default_rng(0)
    H = rng.uniform(100.0, 4000.0, 1000)
    old, new = (jnp.asarray(rng.normal(0.0, 0.3, 1000), dtype) for _ in range(2))
    return z, jnp.asarray(H, dtype), old, new


def _layers(eta, H, z):
    return compute_layer_thickness(eta.astype(jnp.float64), H.astype(jnp.float64), z,
                                   min_water_column_m=10.0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_a_uniform_tracer_stays_uniform_and_content_adds_up(dtype):
    z, H, old, new = _case(dtype)
    h0, h1 = _layers(old, H, z), _layers(new, H, z)
    S = jnp.full(h0.shape, 35.0, dtype)
    out = (S + tracer_change_by_transport(
        S, 35.0 * (h1 - h0), old, new, H, z, 10.0)).astype(dtype)
    np.testing.assert_allclose(out, S, rtol=0.0 if dtype == jnp.float32 else 1e-15)
    # any tracer: h1 T1 = h0 T0 + gain, and the content of many columns has no bias
    T = jnp.asarray(np.random.default_rng(1).uniform(0.0, 30.0, h0.shape), dtype)
    gain = jnp.asarray(np.random.default_rng(2).normal(0.0, 1.0, h0.shape), dtype)
    out = (T + tracer_change_by_transport(T, gain, old, new, H, z, 10.0)).astype(dtype)
    want = jnp.sum(h0 * T + gain)
    off = abs(float((jnp.sum(h1 * out.astype(jnp.float64)) - want) / want))
    assert off < (2e-9 if dtype == jnp.float32 else 1e-15), off
