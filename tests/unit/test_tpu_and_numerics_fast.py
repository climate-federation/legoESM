"""Unit tests for TPU runtime/precision hardening and ``nemo_fast`` barrier bypass."""

from __future__ import annotations

import os
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_tpu_xla_flags_valid_boolean_and_float32_matmul(monkeypatch):
    from legoesm.runtime.backend import (
        TPU_XLA_FLAGS,
        configure_backend,
        detect_backend_pre_init,
        supports_float64,
        tpu_pod_process_count,
    )

    assert TPU_XLA_FLAGS["xla_tpu_enable_latency_hiding_scheduler"] == "true"
    assert supports_float64("tpu") is False

    for k in (
        "JAX_PLATFORMS", "JAX_PLATFORM_NAME", "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "TPU_NAME",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TPU_WORKER_ID", "0")
    monkeypatch.setenv("TPU_WORKER_HOSTNAMES", "tpu-w0,tpu-w1,tpu-w2,tpu-w3")
    assert detect_backend_pre_init() == "tpu"
    assert tpu_pod_process_count() == 4

    monkeypatch.setenv("XLA_FLAGS", "")
    old_prec = jax.config.jax_default_matmul_precision
    try:
        resolved = configure_backend("tpu")
        assert resolved == "tpu"
        assert "--xla_tpu_enable_latency_hiding_scheduler=true" in os.environ["XLA_FLAGS"]
        assert jax.config.jax_default_matmul_precision == "float32"
    finally:
        jax.config.update("jax_default_matmul_precision", old_prec)


def test_tpu_rejects_mixed_and_keeps_conservation_regrid_fp32():
    from legoesm.core.conservation import conservation_accumulator
    from legoesm.grids.conservative_regrid import apply_conservative_regrid
    from legoesm.coupler.grid_remap import make_latlon_remapper
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.runtime.precision import apply_precision
    from legoesm.scaling_preflight import DEVICE_HBM_BYTES

    assert "tpu-v6e" in DEVICE_HBM_BYTES and "tpu-v5p" in DEVICE_HBM_BYTES

    g_src = create_latlon_grid(n_lat=4, n_lon=8)
    g_dst = create_latlon_grid(n_lat=2, n_lon=4)
    w = make_latlon_remapper(g_src, g_dst)
    f32_field = jnp.ones((4, 8), dtype=jnp.float32)

    with patch("legoesm.runtime.backend.get_backend", return_value="tpu"):
        assert conservation_accumulator() == jnp.float32
        remapped = apply_conservative_regrid(f32_field, w)
        assert remapped.dtype == jnp.float32
        if jax.config.jax_enable_x64:
            with pytest.raises(RuntimeError, match="native float64"):
                apply_precision("mixed")


def test_nemo_fast_bypasses_source_store_barrier_and_ordered_solve():
    from legoesm.core.numerics_mode import numerics_scope
    from legoesm.core.source_rounding import (
        nemo_source_barrier,
        nemo_source_round,
        nemo_source_store,
    )
    from legoesm.ocean.physics.vertical_mixing.implicit_solver import (
        nemo_ordered_tridiagonal_solve,
    )

    x = jnp.linspace(1.0, 4.0, 5)
    lower = jnp.array([0.0, -0.2, -0.2, -0.2, -0.2])
    diag = jnp.full(5, 2.5)
    upper = jnp.array([-0.2, -0.2, -0.2, -0.2, 0.0])

    sol_exact = nemo_ordered_tridiagonal_solve(lower, diag, upper, x)
    with numerics_scope("nemo_fast"):
        hlo_store = jax.jit(lambda z: nemo_source_store(lambda y: y * 2.0 + 1.0, z)).lower(x).as_text()
        assert "conditional" not in hlo_store.lower()
        hlo_bar = jax.jit(nemo_source_barrier).lower(x).as_text()
        assert "opt-barrier" not in hlo_bar.lower()
        hlo_rnd = jax.jit(nemo_source_round).lower(x).as_text()
        assert "opt-barrier" not in hlo_rnd.lower()
        hlo_tri = jax.jit(
            lambda l, d, u, r: nemo_ordered_tridiagonal_solve(l, d, u, r)
        ).lower(lower, diag, upper, x).as_text()
        assert "opt-barrier" not in hlo_tri.lower()
        sol_fast = nemo_ordered_tridiagonal_solve(lower, diag, upper, x)
    np.testing.assert_allclose(np.asarray(sol_fast), np.asarray(sol_exact), rtol=1e-13, atol=1e-13)
