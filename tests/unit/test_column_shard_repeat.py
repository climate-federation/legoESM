"""Tests for repeat-column padding & unpadding in column_shard (forward + AD + multi-device)."""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.parallel.column_shard import (
    pad_columns_repeat,
    unpad_columns,
)


def test_pad_columns_repeat_avoids_zero_div_preserves_metadata_and_grad():
    """Repeat padding avoids NaN on 1/x, preserves untouched (ncol+pad)-row
    metadata via padded_mask, and keeps exact gradients."""
    ncol = 5
    n_devices = 4  # pads 5 -> 8 (pad=3)
    x = jnp.linspace(1.0, 5.0, ncol, dtype=jnp.float32)[:, None] * jnp.ones((1, 3), dtype=jnp.float32)
    # Unrelated metadata whose leading dim ALREADY equals ncol + pad = 8!
    meta_8 = jnp.arange(8, dtype=jnp.float32)
    scalar = jnp.asarray(2.0, dtype=jnp.float32)
    tree = {"col": x, "meta_8": meta_8, "scalar": scalar}

    def _column_physics(tr):
        return {
            "col": (tr["col"] ** 2) + 1.0 / tr["col"] + tr["scalar"],
            "meta_8": tr["meta_8"],
            "scalar": tr["scalar"],
        }

    def _loss_unpadded(tr):
        out = _column_physics(tr)
        return jnp.sum(out["col"] * jnp.arange(1, ncol + 1, dtype=jnp.float32)[:, None]) + jnp.sum(out["meta_8"])

    def _loss_padded(tr):
        tr_pad, pad, pmask = pad_columns_repeat(tr, ncol, n_devices)
        assert pad == 3
        assert tr_pad["col"].shape == (8, 3)
        assert tr_pad["meta_8"].shape == (8,)
        out_pad = _column_physics(tr_pad)
        out = unpad_columns(out_pad, ncol, pad, padded_mask=pmask)
        # Untouched 8-row metadata leaf MUST NOT be truncated to 5!
        assert out["meta_8"].shape == (8,)
        return jnp.sum(out["col"] * jnp.arange(1, ncol + 1, dtype=jnp.float32)[:, None]) + jnp.sum(out["meta_8"])

    v_ref, g_ref = jax.value_and_grad(_loss_unpadded)(tree)
    v_pad, g_pad = jax.value_and_grad(_loss_padded)(tree)
    assert np.isfinite(float(v_pad))
    np.testing.assert_allclose(float(v_pad), float(v_ref), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(g_pad["col"]), np.asarray(g_ref["col"]), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(g_pad["meta_8"]), np.asarray(g_ref["meta_8"]), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(g_pad["scalar"]), np.asarray(g_ref["scalar"]), rtol=1e-6, atol=1e-6
    )


def test_pad_columns_repeat_multidevice_sharding_subprocess():
    """Verify real 2-device sharded execution with pad > 0 and exact unpad."""
    code = """
import jax, jax.numpy as jnp, numpy as np
from legoesm.parallel.column_shard import (
    create_column_mesh, pad_columns_repeat, shard_columns, unpad_columns,
)
assert len(jax.devices()) == 2
mesh = create_column_mesh(n_devices=2)
x = jnp.arange(1.0, 6.0, dtype=jnp.float32)[:, None] * jnp.ones((1, 3), dtype=jnp.float32)
padded, pad, pmask = pad_columns_repeat(x, ncol=5, n_devices=2)
assert pad == 1 and padded.shape == (6, 3)
sharded = shard_columns(padded, mesh)
assert not sharded.sharding.is_fully_replicated
out_sharded = jax.jit(lambda a: a * 2.0 + 1.0 / a)(sharded)
out = unpad_columns(out_sharded, ncol=5, pad=pad, padded_mask=pmask)
np.testing.assert_allclose(np.asarray(out), np.asarray(x * 2.0 + 1.0 / x), rtol=1e-6)
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"2-device test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_pad_columns_repeat_edge_cases_and_validation():
    empty = jnp.zeros((0, 2), dtype=jnp.float32)
    out, pad, pmask = pad_columns_repeat(empty, ncol=0, n_devices=2)
    assert pad == 0
    assert out.shape == (0, 2)
    assert pmask is False
    with pytest.raises(ValueError, match="ncol must be >= 0"):
        pad_columns_repeat(empty, ncol=-1, n_devices=2)
    with pytest.raises(ValueError, match="pad >= 0"):
        unpad_columns(jnp.zeros((4, 2)), ncol=4, pad=-1)
    with pytest.raises(ValueError, match="requires padded_mask"):
        unpad_columns(jnp.zeros((8, 2)), ncol=5, pad=3)
