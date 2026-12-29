"""The shared cleanup acts only above its memory-map and memory limits."""

import os
import platform
import subprocess
import sys
from pathlib import Path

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


_FREE_BELOW_A_PINNED_TOP = """
import ctypes
from tests.conftest import _resident_bytes, _return_freed_memory_above

libc = ctypes.CDLL("libc.so.6")
libc.malloc.restype = ctypes.c_void_p
libc.free.argtypes = [ctypes.c_void_p]
size, count = 64 * 1024, 4000
blocks = [libc.malloc(ctypes.c_size_t(size)) for _ in range(count)]
for block in blocks:
    ctypes.memset(block, 1, size)
# The last block pins the top of the heap, so glibc keeps the rest.
for block in blocks[:-1]:
    libc.free(block)
kept = _resident_bytes()
_return_freed_memory_above(2**60)
assert _resident_bytes() > kept - size * count // 4, "trimmed below the limit"
_return_freed_memory_above(0)
assert _resident_bytes() < kept - size * count // 2, "freed memory was kept"
"""


@pytest.mark.skipif(platform.libc_ver()[0] != "glibc", reason="needs glibc")
def test_freed_memory_is_returned_only_above_the_limit():
    # A fresh process without allocator settings that would unmap blocks on free.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MALLOC_") and k not in ("GLIBC_TUNABLES", "LD_PRELOAD")}
    run = subprocess.run([sys.executable, "-c", _FREE_BELOW_A_PINNED_TOP], env=env,
                         cwd=Path(__file__).parents[2], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
