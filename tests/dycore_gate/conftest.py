"""Release JAX compilation caches between gate tests: the probes and factory
builds each compile distinct programs, and keeping every executable alive
across the session costs several GB (OOM at a 6 GB cap, 2026-12-01)."""
import gc

import jax
import pytest


@pytest.fixture(autouse=True)
def _release_jax_caches():
    yield
    jax.clear_caches()
    gc.collect()
