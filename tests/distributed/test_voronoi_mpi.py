"""MPI correctness tests for Voronoi (MPAS) domain decomposition.

Run with::

    mpirun -np 2 python -m pytest tests/distributed/test_voronoi_mpi.py -v
    mpirun -np 4 python -m pytest tests/distributed/test_voronoi_mpi.py -v

Verifies:
- Halo exchange correctness (cell and edge fields)
- Scattered state round-trips through gather
- N-rank MPI step matches single-rank reference
- Mass conservation with global MPI fixer
"""

import os
from functools import partial

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
    MPASPrimitiveEquationConfig,
    MPASPrimitiveEquationModel,
)
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.parallel.voronoi_mpi import (
    _ProjectionLayout,
    gather_state_voronoi,
    make_voronoi_mpi_step,
    make_voronoi_partition_layout,
    scatter_state_voronoi,
)

from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_mpas


def _skip_if_no_mpi():
    """Skip test if not running under MPI."""
    try:
        from mpi4py import MPI
        if MPI.COMM_WORLD.Get_size() < 2:
            pytest.skip("Need at least 2 MPI ranks")
    except ImportError:
        pytest.skip("mpi4py not available")


def _get_mpi_info():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    return comm.Get_rank(), comm.Get_size()


# Serial-vs-MPI equivalence + mass conservation go through the GLOBAL ALLREDUCE
# (mass fixer / global_sum_mpi), which drifts ~1e-9 vs serial under a jax/mpi4jax
# stack outside legoESM's tested range (the point-to-point halo tests below stay
# bit-correct).  xfail those two on an incompatible stack so they are not spurious
# reds, while still REQUIRING a pass once a tested stack (the FFI generation:
# mpi4jax >= 0.9 paired with jax >= 0.10) is installed -- the condition flips off
# automatically then.  VERIFIED green on jax 0.10.1 + mpi4jax 0.9.0.post1
# (2026-07-13): these run as ordinary passes, not xfail/xpass.
from legoesm.parallel.reductions import mpi_stack_outside_tested_range

_xfail_mpi_stack = pytest.mark.xfail(
    mpi_stack_outside_tested_range(),
    reason="jax/mpi4jax outside legoESM's tested MPI range: the global-allreduce "
           "path drifts ~1e-9 vs serial under the incompatible custom-call ABI "
           "(halo exchange stays bit-correct). Install mpi4jax >= 0.9 (the FFI rewrite).",
    strict=False,
    run=True,
)


# Small mesh for fast tests
SUBDIVISION_LEVEL = 2  # 162 cells
NLEV = 5
DT = 600.0


@pytest.fixture(scope="module")
def mesh():
    return create_voronoi_mesh(subdivision_level=SUBDIVISION_LEVEL, lloyd_iterations=5)


@pytest.fixture
def sigma():
    return create_sigma_coordinate(NLEV)


@pytest.fixture(params=["ssp_rk3", "ssp_rk54_scan"])
def config(request):
    """MPAS PE config, parametrized over the integrators that ship under MPI.

    ``ssp_rk54_scan`` is the production library default (what direct MPAS
    construction selects), and it evaluates the TRiSK tendency — including the
    mpi4jax ``sendrecv`` halo exchange — INSIDE ``lax.scan``.  That ordered-
    effect-through-scan path is structurally different from the inline
    ``ssp_rk3``, so the serial-vs-MPI equivalence and mass-conservation tests
    run under BOTH.  (Both pass on the verified FFI stack jax 0.10.x +
    mpi4jax 0.9.x; the ``_xfail_mpi_stack`` guard above only fires on a
    genuinely-incompatible CROSS pairing, not on this shipped production path.)
    """
    return MPASPrimitiveEquationConfig(
        nu_del4=0.0,
        nu_del4_ps=0.0,
        fix_mass=True,
        time_integrator=request.param,
    )


class TestHaloExchange:
    """Verify MPI halo exchange vs simulated exchange."""

    def test_cell_halo_matches_global(self, mesh):
        """Exchanged cell halo values should match global field."""
        _skip_if_no_mpi()
        rank, n_ranks = _get_mpi_info()

        from legoesm.parallel.voronoi_partition import partition_cells_geometric
        cell_owner = partition_cells_geometric(mesh, n_ranks)

        layout = make_voronoi_partition_layout(
            mesh, rank, n_ranks, cell_owner=cell_owner)

        # Global field: cell index as value
        global_field = jnp.arange(mesh.nCells, dtype=jnp.float64)

        # Scatter to local
        from legoesm.parallel.voronoi_partition import scatter_to_local
        local_field = scatter_to_local(global_field, layout.partition, "cell")

        # Exchange halos
        exchanged = layout.halo_exchange.exchange_cell_field(local_field)

        # Verify: all local values (owned + halo) should match global
        expected = global_field[layout.partition.local_cells]
        np.testing.assert_allclose(
            exchanged, expected, atol=1e-14,
            err_msg=f"Rank {rank}: cell halo mismatch")

    def test_edge_halo_matches_global(self, mesh):
        """Exchanged edge halo values should match global field."""
        _skip_if_no_mpi()
        rank, n_ranks = _get_mpi_info()

        from legoesm.parallel.voronoi_partition import partition_cells_geometric
        cell_owner = partition_cells_geometric(mesh, n_ranks)

        layout = make_voronoi_partition_layout(
            mesh, rank, n_ranks, cell_owner=cell_owner)

        global_field = jnp.arange(mesh.nEdges, dtype=jnp.float64)
        from legoesm.parallel.voronoi_partition import scatter_to_local
        local_field = scatter_to_local(global_field, layout.partition, "edge")

        exchanged = layout.halo_exchange.exchange_edge_field(local_field)
        expected = global_field[layout.partition.local_edges]

        np.testing.assert_allclose(
            exchanged, expected, atol=1e-14,
            err_msg=f"Rank {rank}: edge halo mismatch")

    def test_repeated_same_entity_exchange_no_cross_match(self, mesh):
        """Two cell exchanges between the same pair must not cross-match.

        The rank-free halo tags (cell == tag 0 for BOTH calls) rely on order,
        not the tag, to separate two same-entity exchanges between one pair:
        SPMD program order + mpi4jax's ordered effect + MPI non-overtaking.
        This pins that the production MPAS step's double cell exchange (T+p_s,
        then tracers) cannot silently receive the wrong buffer.  The two fields
        share the SAME shape, so a tag cross-match would be SILENT (no size
        error) -- only the value check below would catch it.
        """
        _skip_if_no_mpi()
        rank, n_ranks = _get_mpi_info()

        from legoesm.parallel.voronoi_partition import (
            partition_cells_geometric,
            scatter_to_local,
        )
        cell_owner = partition_cells_geometric(mesh, n_ranks)
        layout = make_voronoi_partition_layout(
            mesh, rank, n_ranks, cell_owner=cell_owner)

        # Two DISTINCT global cell fields, identical shape (disjoint value
        # ranges so a cross-match cannot accidentally look correct).
        field_a = jnp.arange(mesh.nCells, dtype=jnp.float64)
        field_b = -(jnp.arange(mesh.nCells, dtype=jnp.float64) + 1.0)
        a_local = scatter_to_local(field_a, layout.partition, "cell")
        b_local = scatter_to_local(field_b, layout.partition, "cell")

        # BOTH exchanges in ONE compiled function, same order on every rank --
        # the composed-step case the rank-free tag scheme depends on.
        @jax.jit
        def _two_cell_exchanges(a, b):
            a_ex = layout.halo_exchange.exchange_cell_field(a)
            b_ex = layout.halo_exchange.exchange_cell_field(b)
            return a_ex, b_ex

        a_ex, b_ex = _two_cell_exchanges(a_local, b_local)

        np.testing.assert_allclose(
            a_ex, field_a[layout.partition.local_cells], atol=1e-14,
            err_msg=f"Rank {rank}: first cell exchange cross-matched")
        np.testing.assert_allclose(
            b_ex, field_b[layout.partition.local_cells], atol=1e-14,
            err_msg=f"Rank {rank}: second cell exchange cross-matched")


    def test_eager_exchange_compiles_once(self, mesh):
        """An eager exchange (host-side land coupling, CMOR feed) must not
        recompile on every call: the mpi4jax comm wrapper defeats JAX's eager
        cache, which cost >= 120 ms per land exchange at 8 nodes."""
        _skip_if_no_mpi()
        rank, n_ranks = _get_mpi_info()
        from jax import monitoring
        from legoesm.parallel.voronoi_partition import (
            partition_cells_geometric,
            scatter_to_local,
        )
        layout = make_voronoi_partition_layout(
            mesh, rank, n_ranks,
            cell_owner=partition_cells_geometric(mesh, n_ranks))
        field = scatter_to_local(
            jnp.arange(mesh.nCells, dtype=jnp.float64), layout.partition, "cell")
        layout.halo_exchange.exchange_cell_field(field).block_until_ready()

        compiles = []

        def _listen(event, duration, **kw):
            if event == "/jax/core/compile/backend_compile_duration":
                compiles.append(duration)

        monitoring.register_event_duration_secs_listener(_listen)
        try:
            for _ in range(2):
                layout.halo_exchange.exchange_cell_field(
                    field + 1.0).block_until_ready()
        finally:
            monitoring.unregister_event_duration_listener(_listen)
        # Only the eager `field + 1.0` may compile (once); the exchange must not.
        assert len(compiles) <= 1, (
            f"rank {rank}: {len(compiles)} backend compiles across two repeated "
            "eager exchanges")


class TestScatterGather:
    """Verify scatter/gather round-trip."""

    def test_cell_roundtrip(self, mesh):
        """scatter -> gather should recover the global cell field."""
        _skip_if_no_mpi()
        rank, n_ranks = _get_mpi_info()

        from legoesm.parallel.voronoi_partition import partition_cells_geometric
        cell_owner = partition_cells_geometric(mesh, n_ranks)

        layout = make_voronoi_partition_layout(
            mesh, rank, n_ranks, cell_owner=cell_owner)

        global_field = jnp.sin(mesh.latCell) * 1000.0
        from legoesm.parallel.voronoi_partition import scatter_to_local
        local_field = scatter_to_local(global_field, layout.partition, "cell")

        from legoesm.parallel.voronoi_mpi import gather_voronoi_field
        recovered = gather_voronoi_field(local_field, layout.partition, "cell")

        if rank == 0:
            np.testing.assert_allclose(
                recovered, global_field, atol=1e-12,
                err_msg="Cell scatter/gather round-trip failed")


class TestMPIStep:
    """Verify MPI step matches serial reference."""

    @_xfail_mpi_stack
    def test_step_matches_serial(self, mesh, sigma, config):
        """N-rank MPI step should match single-rank serial step."""
        _skip_if_no_mpi()
        rank, n_ranks = _get_mpi_info()

        from legoesm.parallel.voronoi_partition import partition_cells_geometric
        cell_owner = partition_cells_geometric(mesh, n_ranks)

        layout = make_voronoi_partition_layout(
            mesh, rank, n_ranks, cell_owner=cell_owner)

        # Build global state
        global_state = baroclinic_wave_init_mpas(mesh, sigma, perturbed=True)

        # --- Serial reference (all ranks compute for comparison) ---
        model = MPASPrimitiveEquationModel(mesh, sigma, config)
        serial_state = model.step(global_state, DT)

        # --- MPI step ---
        local_state = scatter_state_voronoi(global_state, layout.partition)
        mpi_step = make_voronoi_mpi_step(model, layout, sigma, config)
        local_result = mpi_step(local_state, DT)

        # Gather MPI result
        mpi_global = gather_state_voronoi(local_result, layout.partition)

        if rank == 0:
            # MPI allreduce sums partial results in tree order (not
            # serial order), so FP non-associativity produces O(eps)
            # differences per reduction.  The mass fixer amplifies this
            # through a global-mean correction.  ``rtol=1e-8`` handles the
            # O(1)-magnitude elements; ``atol=1e-8`` is the matching
            # absolute FLOOR for near-zero elements — the velocity field
            # crosses zero (sign reversals across the jet), where a tiny
            # |desired| makes ``rtol*|desired|`` vanish and a single step's
            # reduction-order difference (measured ~3e-9 on ``u``, x64)
            # otherwise trips the default atol=1e-10.  1e-8 is still ~1e-8
            # of the field scale, so a REAL halo/stencil bug (O(1e-2)+) is
            # caught; this only absorbs FP non-associativity on cells whose
            # value happens to be ~0.  Consistent with the documented
            # ~1% MPI-vs-serial envelope in
            # ``test_voronoi_sharded_equivalence``.
            np.testing.assert_allclose(
                mpi_global.T.data, serial_state.T.data,
                rtol=1e-8, atol=1e-8,
                err_msg="MPI T mismatch vs serial")
            np.testing.assert_allclose(
                mpi_global.u.data, serial_state.u.data,
                rtol=1e-8, atol=1e-8,
                err_msg="MPI u mismatch vs serial")
            np.testing.assert_allclose(
                mpi_global.p_s.data, serial_state.p_s.data,
                rtol=1e-8, atol=1e-8,
                err_msg="MPI p_s mismatch vs serial")


class TestMassConservation:
    """Verify global mass is conserved under MPI."""

    @_xfail_mpi_stack
    def test_mass_conserved(self, mesh, sigma, config):
        """Global dry mass should be conserved after MPI stepping."""
        _skip_if_no_mpi()
        rank, n_ranks = _get_mpi_info()

        from legoesm.parallel.voronoi_partition import partition_cells_geometric
        cell_owner = partition_cells_geometric(mesh, n_ranks)

        layout = make_voronoi_partition_layout(
            mesh, rank, n_ranks, cell_owner=cell_owner)

        global_state = baroclinic_wave_init_mpas(mesh, sigma, perturbed=True)
        local_state = scatter_state_voronoi(global_state, layout.partition)

        model = MPASPrimitiveEquationModel(mesh, sigma, config)
        mpi_step = make_voronoi_mpi_step(model, layout, sigma, config)

        # Step 10 times
        state = local_state
        for _ in range(10):
            state = mpi_step(state, DT)

        # Compute local mass contribution (owned cells only)
        owned_area = jnp.where(
            layout.owned_mask_cells,
            layout.local_mesh.areaCell,
            0.0,
        )
        local_mass = jnp.sum(state.p_s.data * owned_area)

        # Global mass via MPI reduction
        from legoesm.parallel.reductions import global_sum_mpi
        global_mass = global_sum_mpi(local_mass)

        # Initial global mass
        initial_mass = jnp.sum(global_state.p_s.data * mesh.areaCell)

        if rank == 0:
            # rtol floor: ``global_mass`` is a rank-partitioned
            # allreduce while ``initial_mass`` is a serial jnp.sum —
            # different summation ORDERS, so 1e-12 agreement is not
            # achievable.  Observed floor 7.5e-9 at total mass ~5e19
            # (ssp_rk3, np=2); pre-existing at HEAD, NOT a halo-batching
            # regression (bisect job 8456934, 2026-06-10).  3e-8 = 4x
            # margin; a real conservation bug sits orders above.
            np.testing.assert_allclose(
                float(global_mass), float(initial_mass), rtol=3e-8,
                err_msg="Mass not conserved under MPI")


class TestConservativeClampMPIStep:
    """Clamp-ON floors under MPI: the per-tracer collectives must execute
    with matching counts on every rank and reproduce the serial result.

    NOTE the iteration-order angle is guarded by the ``sorted(...)`` loop +
    its source pin in test_conservative_positive_clip.py: JAX canonicalizes
    dict-pytree keys at flatten time, so a rank-dependent INSERTION order
    cannot reach the traced loop anyway (codex 2026-07-28 round 3) — this
    test's value is the end-to-end clamp-ON MPI step (collectives, factors,
    serial equivalence).  Compares LOCAL owned cells against the scattered
    serial reference because ``gather_state_voronoi`` does not carry
    ``tracers`` (pre-existing gap, flagged)."""

    @_xfail_mpi_stack
    def test_clamp_on_step_matches_serial(self, mesh, sigma, config):
        _skip_if_no_mpi()
        rank, n_ranks = _get_mpi_info()

        from legoesm.parallel.voronoi_partition import (
            partition_cells_geometric,
            scatter_to_local,
        )
        cell_owner = partition_cells_geometric(mesh, n_ranks)
        layout = make_voronoi_partition_layout(
            mesh, rank, n_ranks, cell_owner=cell_owner)

        cfg = config._replace(conservative_tracer_clamp=True)
        global_state = baroclinic_wave_init_mpas(mesh, sigma, perturbed=True)
        ncell, nlev = global_state.T.data.shape
        rng = np.random.default_rng(9)
        tracers = {}
        for k in ("q_v", "q_i", "N_i"):
            data = jnp.asarray(rng.uniform(0.0, 1e-3, (ncell, nlev)))
            data = data.at[:, 1].add(-2e-4)   # guarantee clamp work
            tracers[k] = global_state.p_s.replace(data=data)
        global_state = global_state._replace(tracers=tracers)

        model = MPASPrimitiveEquationModel(mesh, sigma, cfg)
        serial_state = model.step(global_state, DT)

        local_state = scatter_state_voronoi(global_state, layout.partition)
        mpi_step = make_voronoi_mpi_step(model, layout, sigma, cfg)
        local_result = mpi_step(local_state, DT)

        owned = np.asarray(layout.owned_mask_cells)
        for k in ("q_v", "q_i", "N_i"):
            serial_local = np.asarray(scatter_to_local(
                serial_state.tracers[k].data, layout.partition, "cell"))
            got = np.asarray(local_result.tracers[k].data)
            np.testing.assert_allclose(
                got[owned], serial_local[owned], rtol=1e-7, atol=1e-10,
                err_msg=f"clamp-ON MPI tracer {k} mismatch vs serial "
                        f"on rank {rank}")


class TestPPMStepMPI:
    """The MPI step passes the step dt to the tendency, as the serial step
    does: PPM's swept-mass face values depend on dt, so with the old default
    dt=0 the MPI lane ran a different operator than serial."""

    @_xfail_mpi_stack
    @pytest.mark.parametrize("options", [{}, dict(
        vertical_form="as83", energy_fixer=True, tracer_horizontal_scheme="flux_fct3",
        theta_horizontal_scheme="mpas3")], ids=["ppm", "ppm_third_order"])
    @pytest.mark.parametrize("rain", [False, True], ids=["dry", "rain"])
    def test_ppm_step_matches_serial(self, mesh, options, rain):
        """Third order: every rank builds the edge stencil on its own partition.
        Rain: 1 kg/m^2 leaves each column and every edge speeds up by 30 m/s.
        The energy returned for the rain (third-order case) holds the cells'
        kinetic energy after the physics, so it needs the neighbour's edges,
        which physics on this rank need not know (zero there)."""
        _skip_if_no_mpi()
        import importlib.util
        import pathlib

        from legoesm.core.field import Field
        from legoesm.grids.vertical import make_cam6_l32_levels
        from legoesm.parallel.voronoi_mpi import initialize_voronoi_mpi, required_halo_depth

        path = pathlib.Path(__file__).parents[1] / "unit" / "test_mpas_atmosphere.py"
        spec = importlib.util.spec_from_file_location("_mpas_atm_helpers_mpi_ppm", path)
        h = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(h)
        coord = make_cam6_l32_levels()
        nlev = coord.A_full.shape[0]
        state = h._add_perturbation_hydro(h._make_hydrostatic_state(mesh, nlev), mesh, nlev)
        qv = np.linspace(1e-6, 1.5e-2, nlev)[None, :].repeat(mesh.nCells, 0)
        if options:      # rough sideways, so that the limiter acts
            qv = qv * np.random.default_rng(2).uniform(0.2, 1.0, (mesh.nCells, 1))
        state = state._replace(tracers={"q_v": Field(
            data=jnp.asarray(qv), name="q_v", dims=("nCells", "nlev"), units="kg/kg")})
        config = MPASPrimitiveEquationConfig(
            nu_del2=1.0e5, nu_del4=0.0, nu_del4_ps=0.0, fix_mass=False,
            time_integrator="ssp_rk3", vert_advection_scheme="ppm", **options)
        model = MPASPrimitiveEquationModel(mesh, coord, config)
        physics = None
        if rain:
            from tests.unit.test_dycore_energy_fixer import _move_vapour
            lift = _move_vapour({20: -1.0 / DT})

            def physics(s, m, coord, phys_state=None, forcing=None, owned=None):
                t = lift(s, m, coord)
                return t._replace(du_dt=t.du_dt.replace(
                    data=t.du_dt.data.at[:owned].add(30.0 / DT)))
        serial = model.step(state, DT, physics_fn=physics)
        rank, _, layout = initialize_voronoi_mpi(
            mesh, method="geometric",
            halo_depth=required_halo_depth(config.tracer_horizontal_scheme))
        local = scatter_state_voronoi(state, layout.partition)
        from legoesm.parallel.voronoi_mpi import gather_voronoi_field
        out = make_voronoi_mpi_step(
            model, layout, coord, config, physics_fn=physics and partial(
                physics, owned=layout.partition.n_owned_edges))(local, DT)
        mpi = gather_state_voronoi(out, layout.partition)
        mpi_qv = gather_voronoi_field(out.tracers["q_v"].data, layout.partition, "cell")
        if rank == 0:
            for name in ("T", "p_s"):
                np.testing.assert_allclose(
                    getattr(mpi, name).data, getattr(serial, name).data,
                    rtol=1e-8, atol=1e-8, err_msg=f"MPI {name} vs serial (ppm)")
            np.testing.assert_allclose(
                mpi_qv, serial.tracers["q_v"].data,
                rtol=1e-8, atol=1e-12, err_msg="MPI q_v vs serial (ppm)")


class TestTOFD:
    """TOFD uses R->P->R and requires fresh halos after macmic, not just before physics."""

    def test_native_operator_matches_serial(self, mesh):
        _skip_if_no_mpi()
        from legoesm.core.precision import set_policy, PrecisionPolicy
        from legoesm.grids.vertical import standard_hybrid_levels
        from legoesm.atmosphere.physics.tofd import make_tofd_physics
        from legoesm.parallel.voronoi_partition import partition_cells_geometric, scatter_to_local
        set_policy(PrecisionPolicy.fp64())
        mesh=create_voronoi_mesh(subdivision_level=SUBDIVISION_LEVEL,lloyd_iterations=5)
        assert mesh.areaCell.dtype == jnp.float64
        rank,n_ranks = _get_mpi_info()
        sig=standard_hybrid_levels(NLEV)
        mesh=mesh._replace(tofd_sgh30=80.+160.*jnp.cos(mesh.latCell)**2)
        layout=make_voronoi_partition_layout(mesh,rank,n_ranks,
                    cell_owner=partition_cells_geometric(mesh,n_ranks))
        g0=baroclinic_wave_init_mpas(mesh,sig,perturbed=True,moist=True)
        shape=g0.u.data.shape
        g0=g0._replace(u=g0.u.replace(data=8.*jnp.sin(jnp.arange(np.prod(shape)).reshape(shape)*.71)+2.))
        serial=make_tofd_physics(1800.)(g0,mesh,sig)
        loc=scatter_state_voronoi(g0,layout.partition)
        # Corrupt ALL input halos. Omitting pre-TOFD refresh must fail parity.
        own_c=jnp.asarray(layout.owned_mask_cells);own_e=jnp.asarray(layout.owned_mask_edges)
        loc=loc._replace(u=loc.u.replace(data=jnp.where(own_e[:,None],loc.u.data,100.)),
            T=loc.T.replace(data=jnp.where(own_c[:,None],loc.T.data,200.)),
            p_s=loc.p_s.replace(data=jnp.where(own_c,loc.p_s.data,70000.)),
            tracers={k:f.replace(data=jnp.where(own_c[:,None],f.data,.001)) for k,f in loc.tracers.items()})
        from legoesm.atmosphere.physics.tofd import refresh_tofd_state
        fresh=jax.jit(lambda st: refresh_tofd_state(st,layout.halo_exchange))(loc)
        # Explicitly prove the arbitrary-trailing-dimension tracer exchange,
        # independently of the height response used by the TOFD parity check.
        for key,field in fresh.tracers.items():
            np.testing.assert_array_equal(field.data,
                scatter_to_local(g0.tracers[key].data,layout.partition,'cell'))
        with _ProjectionLayout(layout).scope():     # as in the MPI step
            got=jax.jit(make_tofd_physics(1800.,halo_exchange=layout.halo_exchange))(loc,layout.local_mesh,sig)
        for key,entity in (('du_dt','edge'),('dT_dt','cell'),('tauu_tofd','cell'),('tauv_tofd','cell'),('tofd_ke_heat','cell')):
            mask=np.asarray(own_e if entity=='edge' else own_c)
            expected=scatter_to_local(getattr(serial,key).data,layout.partition,entity)
            np.testing.assert_allclose(getattr(got,key).data[mask],expected[mask],rtol=1e-12,atol=1e-15,
                                       err_msg=f'{n_ranks} ranks {key} native TOFD')

    def test_combined_gradient_matches_serial(self, mesh):
        """Reverse mode through make_physics at the default module_checkpoint:
        JAX refuses the drag's MPI exchange under jax.checkpoint."""
        _skip_if_no_mpi()
        from legoesm.core.precision import set_policy, PrecisionPolicy
        from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
        from legoesm.atmosphere.physics.radiation import RadiationConfig
        from legoesm.atmosphere.physics.convection import ConvectionConfig
        from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
        from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
        from legoesm.grids.vertical import standard_hybrid_levels
        from legoesm.parallel.voronoi_partition import partition_cells_geometric, scatter_to_local
        set_policy(PrecisionPolicy.fp64())
        mesh = create_voronoi_mesh(subdivision_level=SUBDIVISION_LEVEL, lloyd_iterations=5)
        rank, n_ranks = _get_mpi_info()
        sig = standard_hybrid_levels(NLEV)
        mesh = mesh._replace(tofd_sgh30=80. + 160.*jnp.cos(mesh.latCell)**2)
        layout = make_voronoi_partition_layout(mesh, rank, n_ranks,
            cell_owner=partition_cells_geometric(mesh, n_ranks))
        g0 = baroclinic_wave_init_mpas(mesh, sig, perturbed=True, moist=True)
        cfg = PhysicsConfig(radiation=RadiationConfig(scheme='none'),
            convection=ConvectionConfig(scheme='none'), microphysics=MicrophysicsConfig(scheme='none'),
            turbulence=TurbulenceConfig(scheme='none'), tofd_beljaars=True)
        assert cfg.module_checkpoint

        def grads(st, m, halo, own_e, own_c):
            fn = make_physics(cfg, model_type='mpas', dt=1800., surface_bulk_coeffs=None,
                              tofd_halo_exchange=halo)

            def loss(a):
                out = fn(st._replace(u=st.u.replace(data=a[0]), T=st.T.replace(data=a[1])), m, sig)
                out = out[0] if type(out) is tuple else out
                return (1e6*jnp.sum(own_e[:, None]*out.du_dt.data**2)
                        + 1e6*jnp.sum(own_c[:, None]*out.dT_dt.data**2))
            return jax.jit(jax.grad(loss))((st.u.data, st.T.data))
        own_e, own_c = np.asarray(layout.owned_mask_edges), np.asarray(layout.owned_mask_cells)
        with _ProjectionLayout(layout).scope():     # as in the MPI step
            got = grads(scatter_state_voronoi(g0, layout.partition), layout.local_mesh,
                        layout.halo_exchange, jnp.asarray(own_e, float), jnp.asarray(own_c, float))
        ref = grads(g0, mesh, None, jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells))
        for g, r, entity, own in zip(got, ref, ('edge', 'cell'), (own_e, own_c)):
            want = np.asarray(scatter_to_local(r, layout.partition, entity))[own]
            size = np.abs(want).max()
            assert size > 0
            np.testing.assert_allclose(np.asarray(g)[own], want, rtol=0, atol=1e-10*size)

    @pytest.mark.parametrize('macmic',[1,2])
    def test_production_step_effect_matches_serial(self,mesh,macmic):
        _skip_if_no_mpi()
        from legoesm.core.precision import set_policy,PrecisionPolicy
        from legoesm.atmosphere.physics.combined import PhysicsConfig,make_physics
        from legoesm.atmosphere.physics.radiation import RadiationConfig
        from legoesm.atmosphere.physics.convection import ConvectionConfig
        from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
        from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
        from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
        from legoesm.atmosphere.physics.physics_state import init_physics_state
        from legoesm.grids.vertical import standard_hybrid_levels
        from legoesm.parallel.voronoi_partition import partition_cells_geometric
        set_policy(PrecisionPolicy.fp64())
        mesh=create_voronoi_mesh(subdivision_level=SUBDIVISION_LEVEL,lloyd_iterations=5)
        assert mesh.areaCell.dtype == jnp.float64
        rank,n_ranks=_get_mpi_info()
        sig=standard_hybrid_levels(NLEV)
        mesh=mesh._replace(tofd_sgh30=80.+160.*jnp.cos(mesh.latCell)**2)
        layout=make_voronoi_partition_layout(mesh,rank,n_ranks,
            cell_owner=partition_cells_geometric(mesh,n_ranks))
        g0=baroclinic_wave_init_mpas(mesh,sig,perturbed=True,moist=True)
        cfg=MPASPrimitiveEquationConfig(nu_del4=0.,nu_del4_ps=0.,fix_mass=True,
            time_integrator='ssp_rk3',vertical_form='as83')
        dt=60.
        def run(on):
            pc=PhysicsConfig(radiation=RadiationConfig(scheme='none'),
                convection=ConvectionConfig(scheme='none'),microphysics=MicrophysicsConfig(scheme='none'),
                turbulence=TurbulenceConfig(scheme='clubb',clubb=CLUBBConfig(prognostic=True)),
                tofd_beljaars=on)
            serfn=make_physics(pc,model_type='mpas',dt=dt,cld_macmic_num_steps=macmic,surface_bulk_coeffs=None)
            locfn=make_physics(pc,model_type='mpas',dt=dt,cld_macmic_num_steps=macmic,surface_bulk_coeffs=None,
                               tofd_halo_exchange=layout.halo_exchange)
            model=MPASPrimitiveEquationModel(mesh,sig,cfg)
            serial=model.step(g0,dt,physics_fn=serfn,phys_state=init_physics_state(mesh.nCells,NLEV,pc))
            step=make_voronoi_mpi_step(model,layout,sig,cfg,physics_fn=locfn,return_phys_state=True)
            local,_=step(scatter_state_voronoi(g0,layout.partition),dt,
                         phys_state=init_physics_state(layout.local_mesh.nCells,NLEV,pc))
            return serial,gather_state_voronoi(local,layout.partition)
        ser1,mpi1=run(True);ser0,mpi0=run(False)
        if rank==0:
            for key in ('T','u','p_s'):
                s=np.asarray(getattr(ser1,key).data);m=np.asarray(getattr(mpi1,key).data)
                np.testing.assert_allclose(m,s,rtol=1e-8,atol=1e-8)
                eff_s=s-np.asarray(getattr(ser0,key).data)
                eff_m=m-np.asarray(getattr(mpi0,key).data)
                size=float(np.max(np.abs(eff_s)));gap=float(np.max(np.abs(eff_m-eff_s)))
                print(f'TOFD {n_ranks} ranks macmic={macmic} {key}: effect={size:.12g}, gap={gap:.12g}')
                if key in ('T','u'):
                    assert size>1e-6
                    assert gap<.01*size
