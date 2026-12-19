"""Tests that Voronoi/MPAS mesh construction works in both float32 and float64.

Verifies application policy semantics in fresh processes and explicit fp64
geometry in x64 science-test sessions.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import tempfile
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Helper: run a snippet in a *fresh* process so JAX x64 state is clean
# ---------------------------------------------------------------------------

def _run_snippet(code: str, *, env_extra: dict[str, str] | None = None):
    """Execute *code* in a subprocess, return (returncode, stdout, stderr)."""
    import os
    env = os.environ.copy()
    # Ensure x64 is NOT inherited unless we explicitly set it
    env.pop("JAX_ENABLE_X64", None)
    if env_extra:
        env.update(env_extra)
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True, text=True, env=env, timeout=120,
    )
    return result.returncode, result.stdout.strip(), result.stderr.strip()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestVoronoiPrecisionGuard:
    """Verify that create_voronoi_mesh works in both float32 and float64."""

    def test_succeeds_without_x64(self):
        """Must succeed in float32 mode and produce float32 geometry."""
        code = """\
        from legoesm.grids.voronoi import create_voronoi_mesh
        m = create_voronoi_mesh(1, lloyd_iterations=2)
        assert m.areaCell.dtype.name == "float32", f"areaCell dtype: {m.areaCell.dtype}"
        print("OK")
        """
        rc, stdout, stderr = _run_snippet(code)
        assert rc == 0, (
            "create_voronoi_mesh should work without x64, "
            f"but exited {rc}.\nstdout: {stdout}\nstderr: {stderr}"
        )
        assert "OK" in stdout

    def test_succeeds_with_x64(self):
        """Must succeed with x64 and produce float64 geometry."""
        code = """\
        from legoesm.grids.voronoi import create_voronoi_mesh
        import jax
        jax.config.update("jax_enable_x64", True)
        from legoesm.core.precision import PrecisionPolicy, set_policy
        set_policy(PrecisionPolicy.fp64())
        m = create_voronoi_mesh(1, lloyd_iterations=2)
        assert m.areaCell.dtype.name == "float64", f"areaCell dtype: {m.areaCell.dtype}"
        assert m.dvEdge.dtype.name == "float64", f"dvEdge dtype: {m.dvEdge.dtype}"
        assert m.weightsOnEdge.dtype.name == "float64", f"weightsOnEdge dtype: {m.weightsOnEdge.dtype}"
        print("OK")
        """
        rc, stdout, stderr = _run_snippet(
            code, env_extra={"JAX_ENABLE_X64": "1"},
        )
        assert rc == 0, (
            f"create_voronoi_mesh failed with x64 enabled.\n"
            f"stdout: {stdout}\nstderr: {stderr}"
        )
        assert "OK" in stdout

    def test_env_var_enables_x64(self):
        """x64 enables the backend; application storage still defaults to fp32."""
        code = """\
        from legoesm.grids.voronoi import create_voronoi_mesh
        import jax
        from legoesm.core.precision import PrecisionPolicy, get_policy
        assert jax.config.jax_enable_x64
        assert get_policy() == PrecisionPolicy.fp32()
        m = create_voronoi_mesh(1, lloyd_iterations=2)
        print(m.areaCell.dtype)
        """
        rc, stdout, stderr = _run_snippet(
            code, env_extra={"JAX_ENABLE_X64": "1"},
        )
        assert rc == 0, f"Failed with JAX_ENABLE_X64=1.\nstderr: {stderr}"
        assert "float32" in stdout


class TestRequireX64Utility:
    """Unit tests for the require_x64 helper itself."""

    def test_passes_when_x64_enabled(self):
        """No error when x64 is already on."""
        import jax
        jax.config.update("jax_enable_x64", True)
        from legoesm.runtime.backend import require_x64
        # Should not raise
        require_x64("test component")

    def test_error_message_includes_component_name(self):
        """Error message should include the component name."""
        code = """\
        from legoesm.runtime.backend import require_x64
        try:
            require_x64("MyComponent")
        except RuntimeError as e:
            print(str(e))
        """
        rc, stdout, stderr = _run_snippet(code)
        assert "MyComponent" in stdout or "MyComponent" in stderr


def test_science_session_mesh_geometry(small_grid, record_property):
    """The real shared fixture and every floating MPAS field must be fp64."""
    import jax
    import jax.numpy as jnp
    from legoesm.core.precision import PrecisionPolicy, get_policy
    from legoesm.grids.voronoi import create_voronoi_mesh

    if not jax.config.jax_enable_x64:
        pytest.skip("science-session contract requires x64")
    mesh = create_voronoi_mesh(1, lloyd_iterations=2)
    floating = [x for x in mesh if hasattr(x, "dtype")
                and jnp.issubdtype(x.dtype, jnp.floating)]
    lat_roundtrip = mesh.latCell.astype(jnp.float32).astype(jnp.float64)
    extra_precision = float(jnp.abs(mesh.latCell - lat_roundtrip).max())
    record_property("fp32_latitude_roundtrip_delta_rad", extra_precision)
    record_property("floating_mesh_fields", len(floating))
    record_property("mesh_dtypes", ",".join(sorted({str(x.dtype) for x in floating})))
    record_property("shared_grid_dx_dtype", str(small_grid.dx.dtype))
    assert get_policy() == PrecisionPolicy.fp64()
    assert small_grid.dx.dtype == jnp.float64
    assert floating
    assert all(x.dtype == jnp.float64 for x in floating)
    assert all(bool(jnp.isfinite(x).all()) for x in floating)
    assert extra_precision > 0.0  # reject fp32 geometry merely upcast to fp64


@pytest.mark.parametrize("reverse", [False, True])
def test_science_policy_is_independent_of_test_order(reverse):
    """Exercise the actual root hooks, policy tests, and a planted state leak."""
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="precision_order_", dir=root / "tests") as tmp:
        probe = Path(tmp) / "test_order.py"
        probe.write_text(textwrap.dedent("""\
            import jax
            import jax.numpy as jnp
            from legoesm.core.precision import (
                PrecisionPolicy, get_policy, set_policy, get_module_overrides,
                set_module_override,
            )
            from legoesm.grids.voronoi import create_voronoi_mesh

            # Collection happens before fixtures: the session policy must be ready.
            collected_mesh = create_voronoi_mesh(0, lloyd_iterations=0)

            def test_science():
                assert jax.config.jax_enable_x64
                assert get_policy() == PrecisionPolicy.fp64()
                assert get_module_overrides() == {}
                assert collected_mesh.areaCell.dtype == jnp.float64
                assert create_voronoi_mesh(0, lloyd_iterations=0).dcEdge.dtype == jnp.float64

            test_science_after_0 = test_science
            test_science_after_1 = test_science
            test_science_after_2 = test_science

            def test_planted_leak():
                set_policy(PrecisionPolicy.fp32())
                set_module_override("order_control", compute="fp32")
                jax.config.update("jax_enable_x64", False)
        """))
        mutators = [
            str(probe) + "::test_planted_leak",
            "tests/unit/test_precision.py::TestPrecisionPolicy::test_scalar_libm_transcendental_policy",
            "tests/unit/test_precision_modes.py::TestApplyPrecision::test_mixed",
        ]
        if reverse:
            mutators.reverse()
        sentinel = str(probe) + "::test_science"
        args = ["-o", "addopts=", "-q", "-p", "no:cacheprovider", sentinel]
        for i, mutator in enumerate(mutators):
            args.extend([mutator, str(probe) + f"::test_science_after_{i}"])
        rc, stdout, stderr = _run_snippet(
            "import pytest; raise SystemExit(pytest.main(" + repr(args) + "))",
            env_extra={"JAX_ENABLE_X64": "1"},
        )
        assert rc == 0, stdout + "\n" + stderr
        assert "7 passed" in stdout
