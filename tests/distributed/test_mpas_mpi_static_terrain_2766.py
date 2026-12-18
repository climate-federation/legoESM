"""Static terrain stays bitwise static through the MPI MPAS PE step (#2766).

Serial lanes were pinned in #2764; the mpi4jax step moved the zero-tendency
``phis`` by 1-9 ULP per step under SSP-RK34/RK54 (measured with
``scripts/validate/mpas_parallel_terrain_drift.py``).

    mpirun -n 2 python -m pytest tests/distributed/test_mpas_mpi_static_terrain_2766.py
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.parallel.test_mpas_sharded_static_terrain_2766 import INTEGS, _state

MPI = pytest.importorskip("mpi4py.MPI")


@pytest.mark.parametrize("prec", ["fp64", "fp32"])
@pytest.mark.parametrize("integ", INTEGS)
def test_mpi_step_keeps_terrain_bitwise(integ, prec, monkeypatch):
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pem
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel.voronoi_mpi import (
        make_voronoi_mpi_step, make_voronoi_partition_layout,
        scatter_state_voronoi)
    from legoesm.parallel.voronoi_partition import partition_cells_geometric
    comm = MPI.COMM_WORLD
    mesh = create_voronoi_mesh(3, lloyd_iterations=3)
    sigma = create_sigma_coordinate(5)
    cfg = pem.MPASPrimitiveEquationConfig(time_integrator=integ)
    lay = make_voronoi_partition_layout(
        mesh, comm.Get_rank(), comm.Get_size(),
        cell_owner=partition_cells_geometric(mesh, comm.Get_size()))
    model = pem.MPASPrimitiveEquationModel(mesh, sigma, cfg)
    seen: list = []
    real = pem.mpas_model_tendencies

    def spy(s, *a, **k):  # every stage tendency's terrain on this rank
        jax.debug.callback(lambda t: seen.append(np.asarray(t)), s.phis.data)
        return real(s, *a, **k)

    monkeypatch.setattr(pem, "mpas_model_tendencies", spy)
    step = make_voronoi_mpi_step(model, lay, sigma, cfg)
    s0 = scatter_state_voronoi(_state(mesh, sigma.n_levels), lay.partition)
    if prec == "fp64" and not jax.config.jax_enable_x64:
        pytest.skip("fp64 arm needs JAX_ENABLE_X64=1")
    if prec == "fp32":
        s0 = jax.tree.map(lambda x: x.astype(jnp.float32)
                          if jnp.issubdtype(x.dtype, jnp.floating) else x, s0)
    s1 = jax.block_until_ready(step(s0, 120.0))
    jax.effects_barrier()

    own = np.asarray(lay.owned_mask_cells)
    t0, t1 = np.asarray(s0.phis.data)[own], np.asarray(s1.phis.data)[own]
    assert t0.dtype == np.dtype(np.float64 if prec == "fp64" else np.float32)
    assert t1.dtype == t0.dtype
    n_moved = int(np.sum(t1 != t0))
    assert n_moved == 0, f"{integ}/{prec}: terrain moved on {n_moved} owned cells"
    assert seen, "spy never ran: test would be vacuous"
    # Every stage saw this rank's input terrain, halo rows included.
    want = np.asarray(s0.phis.data)
    bad = [i for i, t in enumerate(seen)
           if t.shape != want.shape or not np.array_equal(t, want.astype(t.dtype))]
    assert not bad, (
        f"{integ}/{prec}: stage tendencies {bad} of {len(seen)} saw a terrain "
        f"that is not the input terrain")
