"""Tests for TPU 128-lane minor-axis alignment helpers in ``runtime/backend.py``.

Verifies:
1. Zero-overhead no-op on CPU/GPU/MPS when ``force=False``.
2. Active padding when ``get_backend() == 'tpu'`` (mocked) or ``force=True``,
   including already-aligned pass-through, negative/interior axes, and custom
   ``constant_values``.
3. End-to-end ``jax.jit`` + ``jax.grad`` parity through
   ``tpu_unpad_minor(op(tpu_pad_minor(x)))`` vs unpadded ``op(x)``.
4. Validation errors on invalid ``align``, ``axis``, and ``orig_len``.
"""

from __future__ import annotations

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.runtime.backend import (
    TPU_MINOR_ALIGN,
    tpu_pad_minor,
    tpu_unpad_minor,
)


def test_tpu_pad_minor_noop_on_cpu_and_active_on_tpu():
    x = jnp.arange(4 * 32, dtype=jnp.float32).reshape(4, 32)

    # On CPU (explicitly mocked so test is host-backend independent), pad is a no-op.
    with mock.patch("legoesm.runtime.backend.get_backend", return_value="cpu"):
        xp_cpu, orig = tpu_pad_minor(x)
        assert orig == 32
        assert xp_cpu.shape == (4, 32)
        assert xp_cpu is x

    # Explicit backend override works regardless of host default backend.
    xp_cpu_explicit, orig_e = tpu_pad_minor(x, backend="cpu")
    assert orig_e == 32 and xp_cpu_explicit is x
    xp_tpu_explicit, orig_te = tpu_pad_minor(x, backend="tpu")
    assert orig_te == 32 and xp_tpu_explicit.shape == (4, TPU_MINOR_ALIGN)

    # On mocked TPU, minor axis rounds up to TPU_MINOR_ALIGN (128).
    with mock.patch("legoesm.runtime.backend.get_backend", return_value="tpu"):
        xp_tpu, orig_tpu = tpu_pad_minor(x)
        assert orig_tpu == 32
        assert xp_tpu.shape == (4, TPU_MINOR_ALIGN)
        assert xp_tpu.dtype == x.dtype
        np.testing.assert_array_equal(np.asarray(xp_tpu[:, :32]), np.asarray(x))
        np.testing.assert_array_equal(np.asarray(xp_tpu[:, 32:]), 0.0)

        # Standalone jax.jit(tpu_unpad_minor, static_argnames=...) restores exact input.
        jitted_unpad = jax.jit(tpu_unpad_minor, static_argnames=("orig_len", "axis"))
        xu = jitted_unpad(xp_tpu, orig_len=orig_tpu, axis=-1)
        assert xu.shape == x.shape
        np.testing.assert_array_equal(np.asarray(xu), np.asarray(x))

        # Already aligned -> no-op.
        x128 = jnp.ones((2, 128), dtype=jnp.float32)
        xp128, orig128 = tpu_pad_minor(x128)
        assert orig128 == 128
        assert xp128 is x128
        assert tpu_unpad_minor(xp128, orig128) is x128


def test_tpu_pad_unpad_jit_grad_and_interior_axis():
    x = jnp.linspace(-1.0, 2.0, 3 * 10 * 5, dtype=jnp.float32).reshape(3, 10, 5)

    # Verify non-zero constant_values actually populates padded lanes before unpadding.
    xp_check, n0_check = tpu_pad_minor(x, align=8, axis=1, constant_values=3.0, force=True)
    assert n0_check == 10 and xp_check.shape == (3, 16, 5)
    np.testing.assert_array_equal(np.asarray(xp_check[:, 10:, :]), 3.0)

    def _ref_loss(arr):
        return jnp.sum(jnp.sin(arr) * arr + 0.5 * arr ** 2)

    @jax.jit
    def _padded_loss(arr):
        xp, n0 = tpu_pad_minor(arr, align=8, axis=1, constant_values=3.0, force=True)
        assert xp.shape == (3, 16, 5)
        yp = jnp.sin(xp) * xp + 0.5 * xp ** 2
        y = tpu_unpad_minor(yp, n0, axis=1)
        return jnp.sum(y)

    np.testing.assert_allclose(
        float(_padded_loss(x)), float(_ref_loss(x)), rtol=1e-6, atol=1e-6,
    )
    g_pad = jax.grad(_padded_loss)(x)
    g_ref = jax.grad(_ref_loss)(x)
    np.testing.assert_allclose(
        np.asarray(g_pad), np.asarray(g_ref), rtol=1e-6, atol=1e-6,
    )


def test_tpu_pad_unpad_validation():
    x = jnp.zeros((4, 10), dtype=jnp.float32)
    with pytest.raises(ValueError, match="align"):
        tpu_pad_minor(x, align=0, force=True)
    with pytest.raises(ValueError, match="axis"):
        tpu_pad_minor(x, axis=2, force=True)
    with pytest.raises(ValueError, match="axis"):
        tpu_unpad_minor(x, 10, axis=-3)
    with pytest.raises(ValueError, match="orig_len"):
        tpu_unpad_minor(x, 11)
    with pytest.raises(ValueError, match="orig_len"):
        tpu_unpad_minor(x, -1)
