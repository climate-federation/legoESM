"""JAX 0.10+ Shardy partitioner and ``jax.shard_map`` readiness tests.

Verifies:
  1. Source ratchet: zero remaining ``jax.experimental.shard_map`` imports
     outside ``legoesm/parallel/shard_map_compat.py`` and zero deprecated
     ``check_rep=`` keyword arguments across ``packages/``;
  2. Clean execution under ``JAX_USE_SHARDY_PARTITIONER=1`` with
     ``-W error::DeprecationWarning`` for:
     - 1-D column-sharded ``shard_map`` + ``jax.grad``,
     - 2-D lat/lon mesh ``shard_map`` + ``jax.grad``,
     - 6-face ``fv3_duo_spmd`` halo exchange (parity vs serial).
"""

from __future__ import annotations

import ast
import os
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKAGES_DIR = REPO_ROOT / "packages"
COMPAT_REL = pathlib.Path("packages/core/legoesm/parallel/shard_map_compat.py")


def test_no_deprecated_experimental_shard_map_or_check_rep_in_packages():
    """Every module in packages/ uses legoesm.parallel.shard_map_compat.shard_map
    and check_vma= (never deprecated jax.experimental.shard_map or check_rep=)."""
    bad_imports: list[str] = []
    bad_kwargs: list[str] = []

    for py_path in sorted(PACKAGES_DIR.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT)
        if rel == COMPAT_REL:
            continue
        tree = ast.parse(py_path.read_text(), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module == "jax.experimental.shard_map" or (
                    node.module == "jax.experimental"
                    and any(a.name == "shard_map" for a in node.names)
                ):
                    bad_imports.append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "jax.experimental.shard_map":
                        bad_imports.append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "check_rep":
                        bad_kwargs.append(f"{rel}:{node.lineno}")

    assert not bad_imports, f"Deprecated jax.experimental.shard_map imports: {bad_imports}"
    assert not bad_kwargs, f"Deprecated shard_map check_rep= kwargs: {bad_kwargs}"


def test_shardy_partitioner_1d_2d_and_fv3_duo_spmd_no_deprecation_warnings():
    """Run 1-D column sharding, 2-D mesh sharding (with jax.grad), and
    6-device fv3_duo_spmd halo exchange in a fresh subprocess with
    JAX_USE_SHARDY_PARTITIONER=1 and -W error::DeprecationWarning."""
    script = """
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from legoesm.parallel.shard_map_compat import shard_map
from legoesm.core.fv3_native_duo_stepper import build_six_face_duo_context
from legoesm.grids.fv3_duo_halos import build_jax_duo_halo_tables, ext_scalar_sixface_impl
from legoesm.grids.fv3_duo_spmd import make_ring_ext_scalar_sixface

assert jax.config.jax_use_shardy_partitioner is True
devs = jax.devices()
assert len(devs) == 6, f"expected 6 host CPU devices, got {len(devs)}"

# 1. 1-D column-sharded shard_map + jax.grad under Shardy
mesh_1d = Mesh(np.array(devs[:4]), ("col",))
def col_kernel(x):
    return x * x + 2.0 * x
sharded_1d = jax.jit(
    shard_map(col_kernel, mesh=mesh_1d, in_specs=P("col"), out_specs=P("col"), check_vma=False)
)
x1 = jax.device_put(jnp.linspace(-2.0, 3.0, 16, dtype=jnp.float64), NamedSharding(mesh_1d, P("col")))
y1 = sharded_1d(x1)
np.testing.assert_allclose(np.asarray(y1), np.asarray(col_kernel(x1)), rtol=1e-13, atol=1e-13)
g1 = jax.grad(lambda a: jnp.sum(sharded_1d(a)))(x1)
np.testing.assert_allclose(np.asarray(g1), np.asarray(2.0 * x1 + 2.0), rtol=1e-13, atol=1e-13)

# 2. 2-D (lat, lon) mesh shard_map + psum + jax.grad under Shardy
mesh_2d = Mesh(np.array(devs[:4]).reshape(2, 2), ("lat", "lon"))
def tile_kernel(x):
    mean_lon = jax.lax.psum(jnp.sum(x, axis=1, keepdims=True), "lon") / 8.0
    return x - mean_lon
sharded_2d = jax.jit(
    shard_map(tile_kernel, mesh=mesh_2d, in_specs=P("lat", "lon"), out_specs=P("lat", "lon"), check_vma=False)
)
x2 = jax.device_put(
    jnp.arange(32.0, dtype=jnp.float64).reshape(4, 8),
    NamedSharding(mesh_2d, P("lat", "lon")),
)
y2 = sharded_2d(x2)
y2_ref = x2 - jnp.mean(x2, axis=1, keepdims=True)
np.testing.assert_allclose(np.asarray(y2), np.asarray(y2_ref), rtol=1e-13, atol=1e-13)
g2 = jax.grad(lambda a: jnp.sum(sharded_2d(a) ** 2))(x2)
g2_ref = jax.grad(lambda a: jnp.sum((a - jnp.mean(a, axis=1, keepdims=True)) ** 2))(x2)
np.testing.assert_allclose(np.asarray(g2), np.asarray(g2_ref), rtol=1e-13, atol=1e-13)

# 3. 6-face fv3_duo_spmd halo exchange under Shardy (zero DeprecationWarning, exact parity)
ctx = build_six_face_duo_context(12, 3, use_ext_bundle=True, oracle_conventions=True)
tab = build_jax_duo_halo_tables(ctx["ectx"], ctx["gs6"], nq=1)
mesh_6 = Mesh(np.array(devs), ("face",))
spmd_ext, _ = make_ring_ext_scalar_sixface(tab, "A", mesh_6)
rng = np.random.default_rng(7)
m = 12 + 2 * 3
field = jnp.asarray(rng.standard_normal((6, m, m)), dtype=jnp.float64)
field_sh = jax.device_put(field, NamedSharding(mesh_6, P("face")))
out_spmd = jax.jit(spmd_ext)(field_sh)
out_ref = ext_scalar_sixface_impl(field, tab, "A")
np.testing.assert_allclose(np.asarray(out_spmd), np.asarray(out_ref), rtol=1e-13, atol=1e-13)
"""
    env = os.environ.copy()
    env.pop("JAX_NUM_CPU_DEVICES", None)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_ENABLE_X64"] = "1"
    env["JAX_USE_SHARDY_PARTITIONER"] = "1"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=6"
    proc = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"Shardy subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
