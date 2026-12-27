"""An x64 atmosphere matrix builds its grids and initial states in float64."""
import importlib.util
import os
import pathlib
import sys

import jax
import jax.numpy as jnp
import pytest

os.environ.setdefault("JAX_ENABLE_X64", "1")

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts/matrix/run_atmosphere_test_matrix.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def restore_policy():
    from legoesm.core.precision import get_policy, set_policy
    saved = get_policy()
    yield
    set_policy(saved)


def test_x64_matrix_builds_float64_grids(monkeypatch, restore_policy):
    from legoesm.core.precision import PrecisionPolicy, set_policy
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.voronoi import create_voronoi_mesh
    monkeypatch.setenv("JAX_ENABLE_X64", "1")   # the script reads it at import
    m = _load("_atm_matrix_fp64")
    assert jax.config.jax_enable_x64
    set_policy(PrecisionPolicy.fp32())       # the library default
    monkeypatch.setattr(sys, "argv", ["run_atmosphere_test_matrix.py", "--list"])
    m.main()
    g = create_latlon_grid(18, 36)
    mesh = create_voronoi_mesh(2)
    for a in (g.lat2d, g.lon2d, g.area, mesh.latCell, mesh.areaCell,
              mesh.angleEdge):
        assert a.dtype == jnp.float64
