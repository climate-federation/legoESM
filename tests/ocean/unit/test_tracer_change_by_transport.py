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


@pytest.mark.parametrize("core", ["_mpas", "_latlon"])
def test_a_step_keeps_the_salt_without_64_bits(core):
    """``jax_enable_x64`` off: no sum can fall back on double precision.  The layers
    follow a 1 m wave; from two rounded thicknesses 1e-9 of the salt went in 5 steps."""
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    from tests.ocean.validation import test_friction_heat as cores
    old = get_policy()
    set_policy(PrecisionPolicy.fp32())
    try:
        with jax.enable_x64(False):
            z = create_ocean_z_star(8, H_max=4000.0)
            model, s, _, _, area = getattr(cores, core)(z)
            wave = jnp.cos(jnp.arange(s.eta.data.size) * 0.01).reshape(s.eta.data.shape)
            s = s._replace(
                eta=s.eta.replace(data=wave * s.land_mask.data),
                S=s.S.replace(data=s.S.data + jnp.linspace(-1.0, 1.0, 8)))
            states = [s]
            for _ in range(5):
                states.append(model.step(states[-1], 300.0))
    finally:
        set_policy(old)
    assert states[-1].S.data.dtype == jnp.float32

    def salt(s):
        S = np.asarray(s.S.data, np.float64) + np.asarray(s.S_lo.data, np.float64)
        h = _layers(jnp.asarray(s.eta.data), jnp.asarray(s.H_bathy.data), z)
        wet = np.asarray(s.land_mask.data * area, np.float64)
        return float(np.sum(wet[..., None] * np.asarray(h) * S))
    start, end = salt(states[0]), salt(states[-1])
    assert abs(end / start - 1.0) < 2e-13, end / start - 1.0
