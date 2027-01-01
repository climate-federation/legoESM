"""``conserve_momentum`` in the sharded MPAS hydrostatic step equals the serial
step, default and wide halo.

Run with ``XLA_FLAGS=--xla_force_host_platform_device_count=4``.
"""
from __future__ import annotations

import jax
import numpy as np
import pytest

N_DEV = 4


@pytest.mark.parametrize("wide", [False, True], ids=["default_halo", "wide_halo"])
def test_sharded_step_returns_the_same_momentum(wide, monkeypatch):
    if len(jax.devices("cpu")) < N_DEV or not jax.config.jax_enable_x64:
        pytest.skip(f"needs {N_DEV} host devices and JAX_ENABLE_X64=1")
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pem
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel.mesh import create_voronoi_device_mesh, replicate_pytree
    from legoesm.parallel.sharded_dynamics import make_voronoi_sharded_step
    from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding

    from tests.parallel.test_mpas_sharded_static_terrain_2766 import _state
    monkeypatch.setenv("LEGOESM_MPAS_WIDE_HALO", "1" if wide else "0")
    mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(4), N_DEV)
    sigma = create_sigma_coordinate(5)
    dev = create_voronoi_device_mesh(nCells=mesh.nCells, nEdges=mesh.nEdges,
                                     nVertices=mesh.nVertices, n_devices=N_DEV)
    s0 = _state(mesh, sigma.n_levels)

    def run(on):
        cfg = pem.MPASPrimitiveEquationConfig(
            conserve_momentum=on, time_integrator="ssp_rk34")
        serial = pem.MPASPrimitiveEquationModel(mesh, sigma, cfg).step(s0, 120.0)
        step = make_voronoi_sharded_step(pem.MPASPrimitiveEquationModel(
            replicate_pytree(mesh, dev), sigma, cfg), dev, halo_strategy="ppermute")
        assert step._wide_halo_effective is wide  # noqa: SLF001
        return serial, jax.block_until_ready(step(s0, 120.0))
    on, off = run(True), run(False)
    for f in ("u", "T", "p_s"):
        # what the return adds, lane by lane: the wide halo without it is
        # already 2e-7 m/s off the serial step on one edge (seen 2026-12-26)
        serial, sharded = (np.asarray(getattr(a, f).data - getattr(b, f).data)
                           for a, b in zip(on, off))
        np.testing.assert_allclose(sharded, serial, rtol=1e-5, atol=1e-12, err_msg=f)
        assert (np.abs(serial).max() > 1e-7) == (f == "u")
