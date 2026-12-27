"""Run with mpirun -n 2: hand-built layout plus prognostic turbulence carry.

Halo TKE is deliberately different from its owner's. Only the owner tendency
may enter an edge on the partition cut. This environment requires mpi4py and
mpi4jax; this test is not a substitute for the recording-exchange unit test.
"""
import jax.numpy as jnp
import numpy as np
import pytest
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

from legoesm import constants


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
    # Use constant dry potential temperature to exercise active mixing;
    # the base-commit run must verify sensitivity to the planted TKE difference.
    serial = serial._replace(T=serial.T.replace(
        data=300. * (sigma.pressure_at_full(serial.p_s.data) / constants.p_ref)**constants.kappa))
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
        print("CUT_WIND_MAX_ABS_ERROR", comm.Get_rank(),
              np.max(np.abs(np.asarray(local.u.data)[:len(edges)][cut]
                            - np.asarray(serial.u.data)[edges][cut])))
        np.testing.assert_allclose(
            np.asarray(local.u.data)[:len(edges)][cut],
            np.asarray(serial.u.data)[edges][cut], rtol=1e-8, atol=1e-8,
            err_msg="owner turbulence momentum must reach the partition-cut edges")
        assert get_active_voronoi_layout() is None


@pytest.mark.parametrize("profile", ["neutral", "stable"])
def test_turbulence_combined_gradient_matches_serial(monkeypatch, profile):
    """Default module checkpoints, real MPI and both layout entry paths."""
    import contextlib

    import jax
    from legoesm.atmosphere.physics.tofd import refresh_tofd_state
    from legoesm.parallel import voronoi_mpi as vm
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2, "run this regression with mpirun -n 2"
    assert get_active_voronoi_layout() is None
    set_policy(PrecisionPolicy.fp64())
    mesh = create_voronoi_mesh(subdivision_level=2, lloyd_iterations=5)
    sigma = create_sigma_coordinate(5)
    layout = make_voronoi_partition_layout(
        mesh, comm.Get_rank(), 2, cell_owner=partition_cells_geometric(mesh, 2))
    state = baroclinic_wave_init_mpas(mesh, sigma, perturbed=True, moist=True)
    if profile == "neutral":
        state = state._replace(T=state.T.replace(
            data=300. * (sigma.pressure_at_full(state.p_s.data)
                         / constants.p_ref)**constants.kappa))
    cfg = PhysicsConfig(
        radiation=RadiationConfig(scheme="none"),
        convection=ConvectionConfig(scheme="none"),
        microphysics=MicrophysicsConfig(scheme="none"),
        turbulence=TurbulenceConfig(scheme="tke"))
    assert cfg.module_checkpoint
    fn = make_physics(cfg, model_type="mpas", dt=60., surface_bulk_coeffs=None)

    def make_loss(st, m, halo, own_e, own_c, carry_tke=None):
        carry = init_physics_state(m.nCells, 5, cfg)._replace(
            tke=jnp.full((m.nCells, 5), 0.1) if carry_tke is None else carry_tke)

        def loss(a):
            intermediate = st._replace(u=st.u.replace(data=a[0]), T=st.T.replace(data=a[1]))
            # Reuse the full native-state refresh: derivatives of halo inputs
            # must return to their owners, as in the actual MPI step.
            intermediate = refresh_tofd_state(intermediate, halo)
            out, _ = fn(intermediate, m, sigma, phys_state=carry)
            return (1e6 * jnp.sum(own_e[:, None] * out.du_dt.data**2)
                    + 1e6 * jnp.sum(own_c[:, None] * out.dT_dt.data**2))
        return loss

    def grads(st, m, halo, own_e, own_c):
        return jax.jit(jax.grad(make_loss(st, m, halo, own_e, own_c)))((st.u.data, st.T.data))

    ref = grads(state, mesh, None, jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells))
    if profile == "stable":
        # MYJ's stable-branch gradient moves by about 1e-5 of its size when inputs
        # move by rounding and the serial loss is compiled again. Two ranks cannot
        # agree better than that, so the serial change, not the MPI one, sets the bound.
        rng = np.random.default_rng(0)

        def nudge(x):
            return jnp.asarray(np.asarray(x) * (1. + 1e-15 * rng.uniform(-1., 1., x.shape)))
        near = state._replace(
            u=state.u.replace(data=nudge(state.u.data)), T=state.T.replace(data=nudge(state.T.data)),
            p_s=state.p_s.replace(data=nudge(state.p_s.data)),
            tracers={k: v.replace(data=nudge(v.data)) for k, v in state.tracers.items()})
        moved = jax.jit(jax.grad(make_loss(
            near, mesh, None, jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells),
            carry_tke=nudge(jnp.full((mesh.nCells, 5), 0.1)))))((near.u.data, near.T.data))
        rounding = [np.abs(np.asarray(m) - np.asarray(r)).max() for m, r in zip(moved, ref)]
        print("SERIAL_ROUNDING_CHANGE", comm.Get_rank(), rounding)
    local = scatter_state_voronoi(state, layout.partition)
    own_e, own_c = np.asarray(layout.owned_mask_edges), np.asarray(layout.owned_mask_cells)
    # Global registration reproduces production, including on the base commit.
    # The scoped path is what a hand-built step supplies after #3093.
    for binding in ("step", "global"):
        monkeypatch.setattr(vm, "_active_voronoi_layout", layout if binding == "global" else None)
        scope = (vm._ProjectionLayout(layout).scope() if binding == "step"
                 else contextlib.nullcontext())
        with scope:
            got = grads(local, layout.local_mesh, layout.halo_exchange,
                        jnp.asarray(own_e, float), jnp.asarray(own_c, float))
        for i, (g, r, entity, own) in enumerate(zip(
                got, ref, ("edge", "cell"), (own_e, own_c))):
            want = np.asarray(scatter_to_local(r, layout.partition, entity))[own]
            size = np.abs(want).max()
            assert size > 0
            atol = 1e-10 * size
            if profile == "stable":
                atol = 2 * rounding[i]
                assert atol < 1e-4 * size, "the bound must stay far below a derivative lost at the cut"
            np.testing.assert_allclose(np.asarray(g)[own], want, rtol=0, atol=atol)
