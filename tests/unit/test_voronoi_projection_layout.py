"""The MPI step binds its own projection exchange without arming global MPI."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.core.field import Field
from legoesm.core.state import HydrostaticTendencies, MPASHydrostaticState
from legoesm.grids.voronoi import cell_vector_to_edge_normal
from legoesm.parallel import voronoi_mpi as vm


class RecordingExchange:
    def __init__(self, factor):
        self.factor = factor
        self.calls = []

    def exchange_cell_field(self, field):
        self.calls.append(field.shape)
        return field.at[1].set(self.factor * field[0])


class Model:
    def __init__(self, mesh, sigma_coord, config):
        self.mesh, self.sigma_coord, self.config = mesh, sigma_coord, config


@pytest.fixture
def case(monkeypatch):
    # Isolate the projection: dynamics is the identity; no MPI calls are made.
    monkeypatch.setattr(vm, "dispatch_integrator", lambda state, *args: state)
    monkeypatch.setattr(vm, "_active_voronoi_layout", None)
    mesh = SimpleNamespace(nCells=2, nEdges=1, areaCell=jnp.ones(2),
                           cellsOnEdge=jnp.array([[0], [1]]), angleEdge=jnp.zeros(1))
    sigma = SimpleNamespace(dsigma=jnp.full(2, 0.5))
    config = SimpleNamespace(fix_mass=False, T_min=0, time_integrator="ssp_rk3")
    state = MPASHydrostaticState(
        u=Field(jnp.zeros((1, 2))), T=Field(jnp.full((2, 2), 300.0)),
        p_s=Field(jnp.full(2, 1.e5)), phis=Field(jnp.zeros(2)))

    def layout(factor):
        # Hand-built, two-rank layout; the recording exchange replaces halo row 1.
        return SimpleNamespace(
            rank=0, n_ranks=2, local_mesh=mesh,
            owned_mask_cells=jnp.array([True, False]),
            halo_exchange=RecordingExchange(factor), batched_comm=object(),
            partition=SimpleNamespace(n_owned_cells=1, n_local_cells=2))

    def physics(state, mesh, sigma, phys_state=None, forcing=None):
        du = jnp.full_like(state.T.data, 2.0).at[1].set(100.0)
        projected = cell_vector_to_edge_normal(du, jnp.zeros_like(du), mesh)
        return HydrostaticTendencies(
            du_dt=Field(projected), dT_dt=Field(jnp.zeros_like(state.T.data)),
            dp_s_dt=Field(jnp.zeros_like(state.p_s.data)),
            dphis_dt=Field(jnp.zeros_like(state.phis.data)))

    physics._column_local = True
    return Model(mesh, sigma, config), state, layout, physics


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("active", ["none", "same", "other"])
def test_hand_built_step_uses_its_exchange_and_restores_context(case, monkeypatch, eager, active):
    model, state, layout, physics = case
    first, second = layout(4.0), layout(6.0)
    # Equal-sized but distinct meshes cannot be selected by cell count.
    second.local_mesh = SimpleNamespace(**vars(model.mesh))
    previous = {"none": None, "same": first, "other": second}[active]
    monkeypatch.setattr(vm, "_active_voronoi_layout", previous)
    step1 = vm.make_voronoi_mpi_step(model, first, model.sigma_coord, physics_fn=physics)
    step2 = vm.make_voronoi_mpi_step(model, second, model.sigma_coord, physics_fn=physics)
    assert vm.get_active_voronoi_layout() is previous
    with jax.disable_jit(eager):
        for step, expected in ((step1, 5.0), (step2, 7.0), (step1, 5.0)):
            out = jax.jit(step)(state, 1.0)
            np.testing.assert_array_equal(out.u.data, jnp.full((1, 2), expected))
            np.testing.assert_array_equal(out.T.data, state.T.data)
            np.testing.assert_array_equal(out.p_s.data, state.p_s.data)
            assert vm.get_active_voronoi_layout() is previous
    assert first.halo_exchange.calls and second.halo_exchange.calls
    assert vm.get_matching_voronoi_layout(model.mesh) is previous
    # Serial after MPI: no scope remains. Preserve the legacy active-layout
    # behaviour when one existed before this step; otherwise no exchange.
    du = jnp.array([[2.0, 2.0], [100.0, 100.0]])
    serial = cell_vector_to_edge_normal(du, jnp.zeros_like(du), model.mesh)
    want = {"none": 51.0, "same": 5.0, "other": 7.0}[active]
    np.testing.assert_array_equal(serial, jnp.full((1, 2), want))


def test_failed_physics_does_not_leave_projection_exchange(case):
    model, state, layout, physics = case
    lay = layout(4.0)

    def broken(*args, **kwargs):
        physics(*args, **kwargs)
        raise RuntimeError("planted physics failure")

    broken._column_local = True
    step = vm.make_voronoi_mpi_step(model, lay, model.sigma_coord, physics_fn=broken)
    with pytest.raises(RuntimeError, match="planted physics failure"):
        step(state, 1.0)
    assert lay.halo_exchange.calls, "the exchange must run before the planted failure"
    du = jnp.array([[2.0, 2.0], [100.0, 100.0]])
    np.testing.assert_array_equal(
        cell_vector_to_edge_normal(du, jnp.zeros_like(du), model.mesh),
        jnp.full((1, 2), 51.0))
    assert vm.get_active_voronoi_layout() is None


def test_warmed_nested_jit_retraces_for_layout_and_serial_afterwards(case):
    model, state, layout, physics = case
    cached_project = jax.jit(lambda du, dv: cell_vector_to_edge_normal(du, dv, model.mesh))
    du = jnp.array([[2.0, 2.0], [100.0, 100.0]])
    zero = jnp.zeros_like(du)
    np.testing.assert_array_equal(cached_project(du, zero), jnp.full((1, 2), 51.0))

    def nested(state, mesh, sigma, **kwargs):
        tend = physics(state, mesh, sigma, **kwargs)
        return tend._replace(du_dt=Field(cached_project(du, zero)))

    nested._column_local = True
    first, second = layout(4.0), layout(6.0)
    for lay, expected in ((first, 5.0), (second, 7.0)):
        step = vm.make_voronoi_mpi_step(model, lay, model.sigma_coord, physics_fn=nested)
        for dt in (1.0, 2.0):
            np.testing.assert_array_equal(
                jax.jit(step)(state, dt).u.data, jnp.full((1, 2), dt * expected))
    np.testing.assert_array_equal(cached_project(du, zero), jnp.full((1, 2), 51.0))


@pytest.mark.parametrize("size", ["cells", "edges"])
def test_projection_with_wrong_mesh_in_step_fails_visibly(case, size):
    model, state, layout, physics = case
    change = ({"areaCell": jnp.ones(3)} if size == "cells" else {
        "nEdges": 2, "cellsOnEdge": jnp.tile(model.mesh.cellsOnEdge, (1, 2)),
        "angleEdge": jnp.zeros(2)})
    other = SimpleNamespace(**{**vars(model.mesh), **change})

    def wrong(state, mesh, sigma, **kwargs):
        return physics(state, other, sigma, **kwargs)

    wrong._column_local = True
    step = vm.make_voronoi_mpi_step(model, layout(4.0), model.sigma_coord, physics_fn=wrong)
    with pytest.raises(ValueError, match="projection mesh"):
        step(state, 1.0)


def test_single_rank_step_suppresses_stale_two_rank_projection_layout(case, monkeypatch):
    model, state, layout, physics = case
    stale, single = layout(6.0), layout(4.0)
    single.n_ranks = 1
    monkeypatch.setattr(vm, "_active_voronoi_layout", stale)
    step = vm.make_voronoi_mpi_step(model, single, model.sigma_coord, physics_fn=physics)
    np.testing.assert_array_equal(step(state, 1.0).u.data, jnp.full((1, 2), 51.0))
    assert not single.halo_exchange.calls
    assert not stale.halo_exchange.calls
    assert vm.get_active_voronoi_layout() is stale


def test_carry_step_uses_owner_exchange_across_steps(case):
    model, state, layout, physics = case
    lay = layout(4.0)

    def carrying(state, mesh, sigma, phys_state=None, forcing=None):
        tend = physics(state, mesh, sigma, phys_state=phys_state, forcing=forcing)
        tend = tend._replace(du_dt=tend.du_dt.replace(data=tend.du_dt.data * phys_state))
        return tend, phys_state + 1.0

    carrying._column_local = True
    carrying._requires_phys_state = True
    step = jax.jit(vm.make_voronoi_mpi_step(
        model, lay, model.sigma_coord, physics_fn=carrying, return_phys_state=True))
    carry = jnp.asarray(1.0)
    for expected in (5.0, 15.0):
        state, carry = step(state, 1.0, phys_state=carry)
        np.testing.assert_array_equal(state.u.data, jnp.full((1, 2), expected))
        assert vm.get_active_voronoi_layout() is None
    np.testing.assert_array_equal(carry, jnp.asarray(3.0))
    assert lay.halo_exchange.calls


def test_copied_mesh_in_step_keeps_the_exchange(case):
    """``mesh._replace`` or a JAX transform hands the physics an equal copy."""
    model, state, layout, physics = case
    copy = SimpleNamespace(**vars(model.mesh))

    def copied(state, mesh, sigma, **kwargs):
        return physics(state, copy, sigma, **kwargs)

    copied._column_local = True
    lay = layout(4.0)
    step = vm.make_voronoi_mpi_step(model, lay, model.sigma_coord, physics_fn=copied)
    np.testing.assert_array_equal(step(state, 1.0).u.data, jnp.full((1, 2), 5.0))
    assert lay.halo_exchange.calls

    # A transformed NamedTuple mesh also traces its scalar count leaves. The
    # guard must use array shapes, just as its existing cell-size check does.
    @jax.jit
    def transformed_copy(n_edges):
        traced = SimpleNamespace(**{**vars(copy), "nEdges": n_edges})
        du = jnp.full((2, 2), 2.0).at[1].set(100.0)
        return cell_vector_to_edge_normal(du, jnp.zeros_like(du), traced)

    with vm._ProjectionLayout(lay).scope():
        np.testing.assert_array_equal(
            transformed_copy(jnp.asarray(copy.nEdges)), jnp.full((1, 2), 5.0))


@pytest.mark.parametrize("n_ranks, halo_depth", [(2, 2), (5, 2), (2, 12)])
def test_one_ranks_part_without_a_layout_raises_on_several_ranks(
        monkeypatch, n_ranks, halo_depth):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel import reductions
    from legoesm.parallel.sharded_dynamics import _pad_local_mesh_to
    from legoesm.parallel.voronoi_partition import (
        build_local_mesh, partition_voronoi_mesh, reorder_voronoi_for_sharding)
    monkeypatch.setattr(vm, "_active_voronoi_layout", None)
    mesh = create_voronoi_mesh(subdivision_level=2, lloyd_iterations=2)

    def project(m):
        one = jnp.ones((m.areaCell.shape[0], 2))
        return cell_vector_to_edge_normal(one, one, m)

    parts = [build_local_mesh(mesh, partition_voronoi_mesh(mesh, n_ranks, r, halo_depth=halo_depth))
             for r in range(n_ranks)]
    if halo_depth == 12:                               # the halo covers the sphere
        assert parts[0].nCells == mesh.nCells
    project(parts[0])                                  # one process: allowed
    monkeypatch.setattr(reductions, "mpi_world_size", lambda: n_ranks)
    padded = reorder_voronoi_for_sharding(mesh, 4)
    assert padded.nCells > mesh.nCells
    part = parts[0]
    sharded = _pad_local_mesh_to(part, part.nCells, part.nEdges, part.nVertices)
    for other in (mesh, padded, sharded):              # whole meshes, one device's part: allowed
        project(other)
    for part in parts:
        with pytest.raises(ValueError, match="exchange layout"):
            project(part)
        with pytest.raises(ValueError, match="exchange layout"):
            jax.jit(project)(part)                     # the mark survives a traced copy
