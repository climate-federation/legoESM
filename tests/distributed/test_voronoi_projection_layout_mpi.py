"""Run with mpirun -n 2: hand-built layout plus prognostic turbulence carry.

Halo TKE is deliberately different from its owner's. Only the owner tendency
may enter an edge on the partition cut. This environment requires mpi4py and
mpi4jax; this test is not a substitute for the recording-exchange unit test.
"""
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
    MPASPrimitiveEquationConfig,
    MPASPrimitiveEquationModel,
)
from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_mpas
from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
from legoesm.atmosphere.physics.convection import ConvectionConfig
from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
from legoesm.atmosphere.physics.physics_state import init_physics_state
from legoesm.atmosphere.physics.radiation import RadiationConfig
from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.parallel.voronoi_mpi import (
    get_active_voronoi_layout,
    make_voronoi_mpi_step,
    make_voronoi_partition_layout,
    scatter_state_voronoi,
)
from legoesm.parallel.voronoi_partition import partition_cells_geometric, scatter_to_local


def test_hand_built_layout_turbulence_carry_matches_serial_on_cut():
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2, "run this regression with mpirun -n 2"
    assert get_active_voronoi_layout() is None
    set_policy(PrecisionPolicy.fp64())
    mesh = create_voronoi_mesh(subdivision_level=2, lloyd_iterations=5)
    sigma = create_sigma_coordinate(5)
    owner = partition_cells_geometric(mesh, 2)
    layout = make_voronoi_partition_layout(mesh, comm.Get_rank(), 2, cell_owner=owner)
    cfg = MPASPrimitiveEquationConfig(
        nu_del4=0.0, nu_del4_ps=0.0, fix_mass=True, time_integrator="ssp_rk3")
    pc = PhysicsConfig(
        radiation=RadiationConfig(scheme="none"),
        convection=ConvectionConfig(scheme="none"),
        microphysics=MicrophysicsConfig(scheme="none"),
        turbulence=TurbulenceConfig(scheme="tke"))
    dt = 60.0
    serial_fn = make_physics(pc, model_type="mpas", dt=dt, surface_bulk_coeffs=None)
    local_fn = make_physics(pc, model_type="mpas", dt=dt, surface_bulk_coeffs=None)
    model = MPASPrimitiveEquationModel(mesh, sigma, cfg)
    step = make_voronoi_mpi_step(
        model, layout, sigma, cfg, physics_fn=local_fn, return_phys_state=True)
    serial = baroclinic_wave_init_mpas(mesh, sigma, perturbed=True, moist=True)
    local = scatter_state_voronoi(serial, layout.partition)
    serial_carry = init_physics_state(mesh.nCells, 5, pc)._replace(
        tke=jnp.full((mesh.nCells, 5), 0.1))
    local_carry = init_physics_state(layout.local_mesh.nCells, 5, pc)._replace(
        tke=scatter_to_local(serial_carry.tke, layout.partition, "cell"))
    edges = np.asarray(layout.partition.local_edges[:layout.partition.n_owned_edges])
    c0, c1 = np.asarray(mesh.cellsOnEdge)[:, edges]
    cut = np.asarray(owner)[c0] != np.asarray(owner)[c1]
    assert cut.any(), "the comparison must include partition-cut edges"
    for _ in range(2):
        # Owned TKE is unchanged by the planted violation. The halo copy is a
        # real carry input, not a perturbation of zero or an unused field.
        local_carry = local_carry._replace(tke=jnp.where(
            layout.owned_mask_cells[:, None], local_carry.tke, 10.0))
        assert np.any(np.asarray(local_carry.tke)[~np.asarray(layout.owned_mask_cells)] == 10.0)
        serial = model.step(serial, dt, physics_fn=serial_fn, phys_state=serial_carry)
        serial_carry = model._phys_state
        local, local_carry = step(local, dt, phys_state=local_carry)
        np.testing.assert_allclose(
            np.asarray(local.u.data)[:len(edges)][cut],
            np.asarray(serial.u.data)[edges][cut], rtol=1e-8, atol=1e-8,
            err_msg="owner turbulence momentum must reach the partition-cut edges")
        assert get_active_voronoi_layout() is None
