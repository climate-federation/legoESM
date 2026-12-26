"""The first table load under an outer trace must cache concrete arrays."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
from legoesm.atmosphere.physics.radiation.rrtmgp import rrtmgp


@pytest.mark.parametrize("compute_fp32", [False, True])
def test_first_build_inside_jit_keeps_cache_concrete(monkeypatch, compute_fp32):
    config = RRTMGPConfig(compute_fp32=compute_fp32)
    reference = rrtmgp.RRTMGP.from_legoesm_config(config)
    coefficient = (np.asarray(reference.optics_lib.gas_optics_lw.kmajor)[0, 0, 0, 0]
                   + reference._vmr_lib.global_means["co2"])
    monkeypatch.setattr(rrtmgp, "_legoesm_optics_cache", {})

    def build_and_read(x):
        solver = rrtmgp.RRTMGP.from_legoesm_config(config)
        return (solver.optics_lib.gas_optics_lw.kmajor[0, 0, 0, 0]
                + solver._vmr_lib.global_means["co2"]) * x

    x = jnp.array(2.0)
    value, gradient = jax.jit(jax.value_and_grad(build_and_read))(x)
    np.testing.assert_array_equal(value, coefficient * np.asarray(x))
    np.testing.assert_array_equal(gradient, coefficient)
    cached = rrtmgp.RRTMGP.from_legoesm_config(config)
    # Conversion after leaving the trace rejects cached tracers. Read the
    # derived metadata as well as a raw table; either can otherwise escape.
    assert np.isfinite(np.asarray(cached.optics_lib.gas_optics_lw.key_species)).all()
    assert np.isfinite(np.asarray(cached.optics_lib.gas_optics_lw.t_planck)).all()
    np.testing.assert_array_equal(build_and_read(x), value)
