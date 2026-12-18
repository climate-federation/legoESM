"""Tests for the public persistent-compile-cache entrypoint and its wiring.

The RRTMGP radiation graph cold-compiles in ~2600 s; ``run_amip`` and the
``training`` package do NOT go through ``bootstrap()``/``configure_backend()``,
so they call ``enable_persistent_compile_cache()`` directly to get the
cross-process XLA cache.  These tests pin (a) the public wrapper actually turns
the cache on and is idempotent, and (b) the two drivers keep calling it (a
cheap regression guard so the wiring is not silently dropped).
"""

import importlib
import inspect

import jax
import pytest

from legoesm.runtime import backend as bk


def test_enable_persistent_compile_cache_sets_dir(tmp_path, monkeypatch):
    """Calling the wrapper sets jax_compilation_cache_dir from the env."""
    target = tmp_path / "jit_cache"
    monkeypatch.setenv("LEGOESM_JIT_CACHE_DIR", str(target))
    # This test runs on CPU, where the cache is opt-in (the CPU gate below).
    monkeypatch.setenv(bk.CPU_COMPILE_CACHE_OPT_IN_ENV, "1")

    prev_dir = jax.config.jax_compilation_cache_dir
    prev_secs = jax.config.jax_persistent_cache_min_compile_time_secs
    prev_done = getattr(bk._configure_persistent_jit_cache, "_done", False)
    try:
        # Force a fresh configuration despite the process-global idempotency.
        bk._configure_persistent_jit_cache._done = False
        bk.enable_persistent_compile_cache()
        assert jax.config.jax_compilation_cache_dir == str(target)
        assert target.is_dir()
        # Second call is a no-op (idempotent), must not raise.
        bk.enable_persistent_compile_cache()
    finally:
        bk._configure_persistent_jit_cache._done = prev_done
        jax.config.update("jax_compilation_cache_dir", prev_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", prev_secs)


@pytest.mark.parametrize("backend, enabled", [("cpu", False), ("gpu", True)])
def test_cpu_backend_cache_is_opt_in(tmp_path, monkeypatch, backend, enabled):
    """The persistent cache key is not CPU-microarch-specific: on the CPU
    backend the cache stays OFF unless LEGOESM_ALLOW_CPU_COMPILE_CACHE=1 (a
    coupled test segfaulted on a cross-node AOT load and passed with the
    cache off); a GPU backend is unaffected."""
    target = tmp_path / "jit_cache"
    monkeypatch.setenv("LEGOESM_JIT_CACHE_DIR", str(target))
    monkeypatch.delenv(bk.CPU_COMPILE_CACHE_OPT_IN_ENV, raising=False)
    prev_dir = jax.config.jax_compilation_cache_dir
    prev_secs = jax.config.jax_persistent_cache_min_compile_time_secs
    prev_done = getattr(bk._configure_persistent_jit_cache, "_done", False)
    try:
        bk._configure_persistent_jit_cache._done = False
        bk._configure_persistent_jit_cache(backend)
        assert (jax.config.jax_compilation_cache_dir == str(target)) is enabled
        assert target.is_dir() is enabled
    finally:
        # restore exactly (None included): no cache dir leaks to later tests
        bk._configure_persistent_jit_cache._done = prev_done
        jax.config.update("jax_compilation_cache_dir", prev_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", prev_secs)


def test_disable_via_empty_env(monkeypatch):
    """LEGOESM_JIT_CACHE_DIR="" opts out without raising (escape hatch)."""
    monkeypatch.setenv("LEGOESM_JIT_CACHE_DIR", "")
    prev_done = getattr(bk._configure_persistent_jit_cache, "_done", False)
    try:
        bk._configure_persistent_jit_cache._done = False
        bk.enable_persistent_compile_cache()  # must be a clean no-op
    finally:
        bk._configure_persistent_jit_cache._done = prev_done


def _direct_calls_in_function(fn_node):
    """Yield ast.Call nodes executed directly in ``fn_node`` (excluding nested
    function/class definitions)."""
    import ast

    stack = list(fn_node.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Call):
            yield node
        stack.extend(ast.iter_child_nodes(node))


@pytest.mark.parametrize(
    "script_relpath",
    [
        "scripts/run/run_amip.py",
        "scripts/run/run_coupled.py",
        "scripts/run/run_omip_core2.py",
        "scripts/run/run_lmip_biophys.py",
        "scripts/run/run_dino.py",
    ],
)
def test_run_drivers_call_compile_cache_in_main(script_relpath):
    """Every flagship run driver invokes enable_persistent_compile_cache()
    directly inside main() (excluding comments and nested helper defs)."""
    import ast
    import pathlib

    repo = pathlib.Path(__file__).resolve().parents[2]
    tree = ast.parse((repo / script_relpath).read_text())
    main_fns = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    ]
    assert len(main_fns) == 1, f"expected single main() in {script_relpath}"
    calls = [
        node for node in _direct_calls_in_function(main_fns[0])
        if isinstance(node.func, ast.Name)
        and node.func.id == "enable_persistent_compile_cache"
    ]
    assert len(calls) >= 1, (
        f"{script_relpath}:main() must call enable_persistent_compile_cache()"
    )


def test_training_driver_wires_the_cache():
    """The shared training loop calls enable_persistent_compile_cache() directly."""
    import ast

    mod = importlib.import_module("legoesm.training.training_driver")
    tree = ast.parse(inspect.getsource(mod._training_loop))
    fn = tree.body[0]
    calls = [
        node for node in _direct_calls_in_function(fn)
        if isinstance(node.func, ast.Name)
        and node.func.id == "enable_persistent_compile_cache"
    ]
    assert len(calls) >= 1, "_training_loop must call enable_persistent_compile_cache()"


def test_min_compile_secs_env_propagates(tmp_path, monkeypatch):
    """LEGOESM_JIT_CACHE_MIN_SECS is forwarded to jax_persistent_cache_min_compile_time_secs."""
    target = tmp_path / "jit_cache_min_secs"
    monkeypatch.setenv("LEGOESM_JIT_CACHE_DIR", str(target))
    monkeypatch.setenv("LEGOESM_JIT_CACHE_MIN_SECS", "7.5")
    monkeypatch.setenv(bk.CPU_COMPILE_CACHE_OPT_IN_ENV, "1")

    prev_dir = jax.config.jax_compilation_cache_dir
    prev_secs = jax.config.jax_persistent_cache_min_compile_time_secs
    prev_done = getattr(bk._configure_persistent_jit_cache, "_done", False)
    try:
        bk._configure_persistent_jit_cache._done = False
        bk.enable_persistent_compile_cache()
        assert jax.config.jax_compilation_cache_dir == str(target)
        assert float(jax.config.jax_persistent_cache_min_compile_time_secs) == pytest.approx(7.5)
    finally:
        bk._configure_persistent_jit_cache._done = prev_done
        jax.config.update("jax_compilation_cache_dir", prev_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", prev_secs)
