"""The shared cleanup drops compiled code only above its memory-map count."""

import sys

import jax
import jax.numpy as jnp
import pytest

from tests.conftest import _clear_compiled_code_above


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc/self/maps")
def test_compiled_code_is_dropped_only_above_the_count():
    f = jax.jit(lambda x: x + 1)
    f(jnp.ones(3))
    _clear_compiled_code_above(10**9)
    assert f._cache_size() == 1
    _clear_compiled_code_above(0)
    assert f._cache_size() == 0
