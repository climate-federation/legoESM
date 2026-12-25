"""Run with mpirun -n 2: hand-built layout plus prognostic turbulence carry.

Halo TKE is deliberately different from its owner's. Only the owner tendency
may enter an edge on the partition cut. This environment requires mpi4py and
mpi4jax; this test is not a substitute for the recording-exchange unit test.
"""
import os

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

# Original stable-profile calibration, CPU/fp64, JAX 0.9.2: three relative
# perturbation sizes (1e-16, 1e-15, 1e-14), four seeds, both owned-input sets.
# The native u/T sweep and the broader u/T/p_s/phis/tracers/TKE sweep are SERIAL
# against SERIAL; see _measure_stable_gradient and report_r3.md. The zero-noise
# arm follows the same construction. These are maximum serial gradient changes,
# separately for edge wind [loss units s/m] and cell temperature [loss units/K].
# Twice these values is an empirical regression margin for the stable case,
# not a proved bound on the exact derivative. MPI residuals do not set it.
# The neutral case retains its original 1e-10 * owned-reference-scale tolerance.
_STABLE_SERIAL_SENSITIVITY = (4.1561655647007895e-13, 1.5318033670915494e-11)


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

    def make_loss(st, m, halo, own_e, own_c, *, carry_tke=None, physics_fn=fn):
        carry = init_physics_state(m.nCells, 5, cfg)._replace(
            tke=jnp.full((m.nCells, 5), 0.1) if carry_tke is None else carry_tke)

        def loss(a):
            intermediate = st._replace(u=st.u.replace(data=a[0]), T=st.T.replace(data=a[1]))
            # Reuse the full native-state refresh: derivatives of halo inputs
            # must return to their owners, as in the actual MPI step.
            intermediate = refresh_tofd_state(intermediate, halo)
            out, _ = physics_fn(intermediate, m, sigma, phys_state=carry)
            return (1e6 * jnp.sum(own_e[:, None] * out.du_dt.data**2)
                    + 1e6 * jnp.sum(own_c[:, None] * out.dT_dt.data**2))
        return loss

    def grads(st, m, halo, own_e, own_c):
        return jax.jit(jax.grad(make_loss(st, m, halo, own_e, own_c)))((st.u.data, st.T.data))

    ref = grads(state, mesh, None, jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells))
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
        if profile == "stable" and binding == "step" and os.environ.get("I3093_DIAGNOSTICS"):
            _measure_stable_gradient(state, mesh, sigma, cfg, layout, ref, got, make_loss)
        for i, (g, r, entity, own) in enumerate(zip(
                got, ref, ("edge", "cell"), (own_e, own_c))):
            want = np.asarray(scatter_to_local(r, layout.partition, entity))[own]
            size = np.abs(want).max()
            assert size > 0
            atol = (2 * _STABLE_SERIAL_SENSITIVITY[i] if profile == "stable"
                    else 1e-10 * size)
            np.testing.assert_allclose(np.asarray(g)[own], want, rtol=0, atol=atol)


def _measure_stable_gradient(state, mesh, sigma, cfg, layout, ref, got, make_loss):
    """Opt-in round-3 instrument; writes raw arrays, never chooses a tolerance."""
    import hashlib
    import inspect
    import json
    import subprocess
    import sys
    from pathlib import Path

    import jax
    from legoesm.atmosphere.physics.tofd import refresh_tofd_state
    from legoesm.atmosphere.physics.turbulence import myj_wrf, tke
    from legoesm.atmosphere.physics.turbulence.integration import make_turbulence_physics
    from legoesm.parallel import voronoi_mpi as vm
    from legoesm.parallel.voronoi_partition import build_local_mesh
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    part = layout.partition
    lc, le = np.asarray(part.local_cells), np.asarray(part.local_edges)
    own_c, own_e = np.asarray(layout.owned_mask_cells), np.asarray(layout.owned_mask_edges)
    local = scatter_state_voronoi(state, part)
    outdir = Path(os.environ["I3093_DIAGNOSTICS"])
    outdir.mkdir(parents=True, exist_ok=True)
    arrays = {"cell_ids": lc[own_c], "edge_ids": le[own_e],
              "lat_deg": np.rad2deg(np.asarray(mesh.latCell)),
              "lon_deg": np.rad2deg(np.asarray(mesh.lonCell))}
    summary = {"rank": rank, "config": repr(cfg), "jax": jax.__version__,
               "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "x64": jax.config.x64_enabled, "backend": jax.default_backend(),
               "flags": {k: v for k, v in os.environ.items()
                         if k.startswith(("JAX_", "LEGOESM_", "MPI4JAX_", "I3093_"))}}
    serial_loss = jax.jit(make_loss(
        state, mesh, None, jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells)))
    serial_grad = jax.jit(jax.grad(make_loss(
        state, mesh, None, jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells))))
    x = (state.u.data, state.T.data)
    for a, b in zip(serial_grad(x), ref):
        np.testing.assert_array_equal(a, b)
    envelope = [np.zeros_like(r) for r in ref]
    trials = []
    # Only this rank's OWNED native inputs change; serial contains the whole globe.
    masks = [np.zeros(mesh.nEdges, bool), np.zeros(mesh.nCells, bool)]
    masks[0][le[own_e]] = True
    masks[1][lc[own_c]] = True
    for eps in (1e-16, 1e-15, 1e-14):
        for seed in range(4):
            rng = np.random.default_rng(seed)
            xp = tuple(jnp.asarray(np.asarray(a) * (1. + eps * rng.uniform(-1., 1., a.shape)
                                                  * mask[:, None]))
                       for a, mask in zip(x, masks))
            gp = serial_grad(xp)
            delta = [np.abs(np.asarray(g) - np.asarray(r)) for g, r in zip(gp, ref)]
            for entity, d in zip(("edge", "cell"), delta):
                arrays[f"trial_{eps}_{seed}_{entity}"] = d
            envelope = [np.maximum(e, d) for e, d in zip(envelope, delta)]
            trials.append({"eps": eps, "seed": seed,
                           "changed_inputs": [int(np.count_nonzero(np.asarray(a) != np.asarray(b)))
                                              for a, b in zip(x, xp)],
                           "max_gradient_change": [float(d.max()) for d in delta]})
    summary["sensitivity"] = trials
    # Also perturb closure inputs (pressure, vapour, geopotential, TKE), not
    # just the two differentiated arguments. Each changed closure is compiled
    # afresh, as a new physical state is in this fixture's serial reference.
    all_trials = []
    all_envelope = [np.zeros_like(r) for r in ref]

    def perturbed_inputs(eps, seed):
        rng = np.random.default_rng(seed)

        def perturb(a, mask):
            mask = mask.reshape((-1,) + (1,) * (a.ndim - 1))
            return jnp.asarray(np.asarray(a) * (
                1. + eps * rng.uniform(-1., 1., a.shape) * mask))

        xp = tuple(perturb(a, mask) for a, mask in zip(x, masks))
        sp = state._replace(
            p_s=state.p_s.replace(data=perturb(state.p_s.data, masks[1])),
            phis=state.phis.replace(data=perturb(state.phis.data, masks[1])),
            tracers={k: v.replace(data=perturb(v.data, masks[1]))
                     for k, v in state.tracers.items()})
        tkep = perturb(jnp.full_like(state.T.data, .1), masks[1])
        return xp, sp, tkep

    zero_x, zero_state, zero_tke = perturbed_inputs(0., 0)
    original_arrays = (state.u.data, state.T.data, state.p_s.data, state.phis.data,
                       *(v.data for v in state.tracers.values()), jnp.full_like(state.T.data, .1))
    zero_arrays = (*zero_x, zero_state.p_s.data, zero_state.phis.data,
                   *(v.data for v in zero_state.tracers.values()), zero_tke)
    for a, b in zip(original_arrays, zero_arrays):
        assert np.asarray(a).dtype == np.asarray(b).dtype
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    all_baseline = jax.jit(jax.grad(make_loss(
        zero_state, mesh, None, jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells),
        carry_tke=zero_tke)))(zero_x)
    summary["all_input_zero_control"] = [
        float(np.max(np.abs(g - r))) for g, r in zip(all_baseline, ref)]
    for a, b in zip(all_baseline, ref):
        np.testing.assert_array_equal(a, b)
    for entity, g in zip(("edge", "cell"), all_baseline):
        arrays[entity + "_all_baseline"] = np.asarray(g)
    for eps in (1e-16, 1e-15, 1e-14):
        for seed in range(4):
            xp, sp, tkep = perturbed_inputs(eps, seed)
            gp = jax.jit(jax.grad(make_loss(
                sp, mesh, None, jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells), carry_tke=tkep)))(xp)
            delta = [np.abs(np.asarray(g) - np.asarray(r)) for g, r in zip(gp, all_baseline)]
            for entity, d in zip(("edge", "cell"), delta):
                arrays[f"all_trial_{eps}_{seed}_{entity}"] = d
            all_envelope = [np.maximum(e, d) for e, d in zip(all_envelope, delta)]
            all_trials.append({"eps": eps, "seed": seed,
                               "max_gradient_change": [float(d.max()) for d in delta]})
    summary["all_input_sensitivity"] = all_trials
    for entity, a in zip(("edge", "cell"), all_envelope):
        arrays[entity + "_all_sensitivity"] = a
    # A purely serial decomposition of the same objective isolates AD/reduction
    # arithmetic from MPI transposes. Both ranks evaluate a global-mesh loss;
    # only diagnostic NumPy gradients are gathered and summed on the host.
    split_grad = jax.jit(jax.grad(make_loss(
        state, mesh, None, jnp.asarray(masks[0], float), jnp.asarray(masks[1], float))))(x)
    split_parts = comm.allgather(tuple(np.asarray(g) for g in split_grad))
    split_sum = tuple(np.sum(np.stack([p[i] for p in split_parts]), axis=0) for i in range(2))
    summary["serial_split_sum_max_gradient_change"] = [
        float(np.max(np.abs(g - r))) for g, r in zip(split_sum, ref)]
    for entity, g in zip(("edge", "cell"), split_sum):
        arrays[entity + "_serial_split_sum"] = g
    # Complete global permutation, with this local mesh's exact cell order first.
    # Keep every edge and vertex: this isolates cell order without truncating stencils.
    perm = np.concatenate([lc, np.setdiff1d(np.arange(mesh.nCells), lc)])
    inv = np.argsort(perm)
    fullpart = part._replace(
        local_cells=perm, local_edges=np.arange(mesh.nEdges),
        local_vertices=np.arange(mesh.nVertices),
        cell_g2l=inv, edge_g2l=np.arange(mesh.nEdges), vertex_g2l=np.arange(mesh.nVertices),
        n_local_cells=mesh.nCells, n_local_edges=mesh.nEdges, n_local_vertices=mesh.nVertices)
    reordered = build_local_mesh(mesh, fullpart)
    reordered_state = scatter_state_voronoi(state, fullpart)
    rg = jax.jit(jax.grad(make_loss(reordered_state, reordered, None,
                                  jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells))))(
                                      (reordered_state.u.data, reordered_state.T.data))
    rg = (np.asarray(rg[0]), np.asarray(rg[1])[inv])
    summary["reordered_max_gradient_change"] = [
        float(np.max(np.abs(g - r))) for g, r in zip(rg, ref)]
    for i, entity in enumerate(("edge", "cell")):
        ids = (le[own_e], lc[own_c])[i]
        own = (own_e, own_c)[i]
        arrays[entity + "_reference"] = np.asarray(ref[i])
        arrays[entity + "_sensitivity"] = envelope[i]
        arrays[entity + "_reordered"] = rg[i]
        arrays[entity + "_mismatch"] = np.asarray(got[i])[own] - np.asarray(ref[i])[ids]
        arrays[entity + "_gradient"] = np.asarray(got[i])[own]
        summary[entity + "_max_mismatch"] = float(np.max(np.abs(arrays[entity + "_mismatch"])))

    # Capture actual adapter arguments and its MYJ column dictionary at trace
    # time; no reimplementation of heights, surface exchange or branch formulae.
    raw_fn = make_turbulence_physics(cfg.turbulence, model_type="mpas", dt=60.)
    names = tuple(inspect.signature(tke.tke_turbulence).parameters)[:-2]
    direct_grad = jax.jit(jax.grad(make_loss(
        state, mesh, None, jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells), physics_fn=raw_fn)))(x)
    summary["direct_serial_loss"] = float(jax.jit(make_loss(
        state, mesh, None, jnp.ones(mesh.nEdges), jnp.ones(mesh.nCells), physics_fn=raw_fn))(x))
    summary["direct_serial_max_gradient_change"] = [
        float(np.max(np.abs(g - r))) for g, r in zip(direct_grad, ref)]
    for entity, g in zip(("edge", "cell"), direct_grad):
        arrays[entity + "_direct_serial"] = np.asarray(g)

    def inputs(st, m, halo):
        carry = init_physics_state(m.nCells, 5, cfg)._replace(tke=jnp.full((m.nCells, 5), .1))
        saved = {}

        def watch(frame, event, arg):
            if event == "return" and frame.f_code is tke.tke_turbulence.__code__:
                saved.update(frame.f_locals)

        def traced(a):
            intermediate = st._replace(u=st.u.replace(data=a[0]), T=st.T.replace(data=a[1]))
            previous = sys.getprofile()
            sys.setprofile(watch)
            try:
                refreshed = refresh_tofd_state(intermediate, halo)
                raw_fn(refreshed, m, sigma, phys_state=carry)
            finally:
                sys.setprofile(previous)
            return ({name: saved[name] for name in names}, saved["cols"])
        return jax.jit(traced)((st.u.data, st.T.data))

    serial_inputs, serial_cols = inputs(state, mesh, None)
    with vm._ProjectionLayout(layout).scope():
        local_inputs, local_cols = inputs(local, layout.local_mesh, layout.halo_exchange)

    audits = []

    def audit(name, a, b, ids, axis=0, owned=None):
        a, b = np.asarray(a), np.asarray(b)
        want = np.take(a, ids, axis=axis)
        diff = np.abs(b - want) if b.dtype.kind != "b" else b != want
        axes = tuple(i for i in range(diff.ndim) if i != axis)
        per = np.max(diff, axis=axes) if axes else diff
        row = {"name": name, "global_dtype": str(a.dtype), "local_dtype": str(b.dtype),
               "shape": list(b.shape), "max_abs": float(np.max(diff)),
               "different_values": int(np.count_nonzero(b != want)),
               "bit_identical": (a.dtype == b.dtype and np.ascontiguousarray(b).tobytes()
                                 == np.ascontiguousarray(want).tobytes())}
        if owned is not None:
            row.update(owned_max=float(per[owned].max()), halo_max=float(per[~owned].max()))
        audits.append(row)
        arrays["audit_" + name + "_global"] = want
        arrays["audit_" + name + "_local"] = b

    serial_carry = init_physics_state(mesh.nCells, 5, cfg)._replace(
        tke=jnp.full((mesh.nCells, 5), .1))
    local_carry = init_physics_state(layout.local_mesh.nCells, 5, cfg)._replace(
        tke=jnp.full((layout.local_mesh.nCells, 5), .1))
    carry_names = ("tke", "surface_T_sfc_override", "surface_wth_override", "surface_wqv_override",
                   "surface_shflx_override_w_m2", "surface_lhflx_override_w_m2",
                   "surface_evap_override_kg_m2_s", "surface_tau_x_override_pa",
                   "surface_tau_y_override_pa")
    summary["absent_carry_inputs"] = []
    for name in carry_names:
        a, b = getattr(serial_carry, name), getattr(local_carry, name)
        if a is None:
            assert b is None
            summary["absent_carry_inputs"].append(name)
        else:
            audit("carry_" + name, a, b, lc, owned=own_c)
    for name in names:
        audit("kernel_" + name, serial_inputs[name], local_inputs[name], lc, owned=own_c)
    for name in serial_cols:
        audit("myj_" + name, serial_cols[name], local_cols[name], lc, owned=own_c)
    for name, a in state._asdict().items():
        if hasattr(a, "replace") and hasattr(a, "data"):
            ids, own = (le, own_e) if name == "u" else (lc, own_c)
            audit("state_" + name, a.data, getattr(local, name).data, ids, owned=own)
    for name in state.tracers or {}:
        audit("tracer_" + name, state.tracers[name].data, local.tracers[name].data, lc, owned=own_c)
    for name in ("areaCell", "dvEdge", "dcEdge", "angleEdge"):
        ids, own = (lc, own_c) if name == "areaCell" else (le, own_e)
        audit("mesh_" + name, getattr(mesh, name), getattr(layout.local_mesh, name), ids, owned=own)
    # Integer indices are compared in GLOBAL coordinates; -1 stays a sentinel.
    for name, ids, targets, own in (("edgesOnCell", lc, le, own_c),
                                     ("cellsOnEdge", le, lc, own_e)):
        b = np.asarray(getattr(layout.local_mesh, name))
        mapped = np.where(b >= 0, targets[np.maximum(b, 0)], -1).astype(b.dtype)
        audit("mesh_" + name, getattr(mesh, name), mapped, ids, axis=1, owned=own)
    for name, a in sigma._asdict().items():
        if hasattr(a, "shape"):
            audit("sigma_" + name, a, a, np.arange(a.shape[0]))
    summary["input_audit"] = audits

    # Trace the actual branch implementation inside vmap, returning diagnostics
    # before leaving that transform (avoids leaking a BatchTracer).
    def branch(c):
        saved = {}

        def watch(frame, event, arg):
            if event == "return" and frame.f_code is myj_wrf.mixlen.__code__:
                saved.update({k: frame.f_locals[k] for k in ("stab", "forb", "gm", "gh", "el")})
            if event == "return" and frame.f_code is myj_wrf.prodq2.__code__:
                saved.update({k: frame.f_locals[k] for k in (
                    "noturb", "h1", "h2", "h3", "floor", "q2raw")})
        previous = sys.getprofile()
        sys.setprofile(watch)
        try:
            out = myj_wrf.myjpbl_column(**c, cfg=cfg.turbulence.tke.myj)
        finally:
            sys.setprofile(previous)
        return dict(saved, tke=out.tke[::-1])

    diag_fn = jax.jit(jax.vmap(branch))
    diag = diag_fn(serial_cols)
    local_diag = diag_fn(local_cols)
    for name, a in diag.items():
        arrays["branch_" + name] = np.asarray(a)
        audit("branch_" + name, a, local_diag[name], lc, owned=own_c)
    # Graph distance: cut-adjacent cells are 0, then shortest cell-neighbour hops.
    owner = partition_cells_geometric(mesh, 2)
    coe = np.asarray(mesh.cellsOnEdge)
    cut = owner[coe[0]] != owner[coe[1]]
    distance = np.full(mesh.nCells, mesh.nCells, int)
    distance[np.unique(coe[:, cut])] = 0
    for _ in range(mesh.nCells):
        old = distance.copy()
        np.minimum.at(distance, coe[0], old[coe[1]] + 1)
        np.minimum.at(distance, coe[1], old[coe[0]] + 1)
        if np.array_equal(old, distance):
            break
    arrays["cell_distance_hops"] = distance
    arrays["edge_distance_hops"] = distance[coe].min(axis=0)

    # Global distributed loss = SUM of owned local losses, exactly the loss whose
    # owned derivative the MPI transpose constructs. Perturb owner ONLY.
    with vm._ProjectionLayout(layout).scope():
        local_loss = jax.jit(make_loss(local, layout.local_mesh, layout.halo_exchange,
                                      jnp.asarray(own_e, float), jnp.asarray(own_c, float)))
        lx = (local.u.data, local.T.data)
        local_loss(lx).block_until_ready()
    mismatch = arrays["cell_mismatch"]
    ci, level = np.unravel_index(np.abs(mismatch).argmax(), mismatch.shape)
    candidates = comm.allgather((float(abs(mismatch[ci, level])), int(lc[own_c][ci]), int(level)))
    _, cell, level = max(candidates)
    summary["worst_cell"] = cell
    summary["worst_level_top_down"] = level
    summary["serial_loss"] = float(serial_loss(x))
    summary["serial_worst_gradient"] = float(ref[1][cell, level])
    local_index = np.flatnonzero(lc == cell)
    owned_index = [int(i) for i in local_index if own_c[i]]
    own_grad = float(got[1][owned_index[0], level]) if owned_index else 0.
    summary["distributed_worst_gradient"] = comm.allreduce(own_grad)
    fd = []
    for h in (1e-1, 2e-2, 1e-2, 5e-3, 1e-3, 1e-4, 1e-5, 1e-6):
        sl = []
        ml = []
        for sign in (-1, 1):
            sl.append(float(serial_loss((x[0], x[1].at[cell, level].add(sign * h)))))
            lt = lx[1]
            if owned_index:
                lt = lt.at[owned_index[0], level].add(sign * h)
            with vm._ProjectionLayout(layout).scope():
                ml.append(comm.allreduce(float(local_loss((lx[0], lt)))))
        fd.append({"h_K": h, "serial": (sl[1] - sl[0]) / (2 * h),
                   "distributed": (ml[1] - ml[0]) / (2 * h)})
    summary["finite_differences"] = fd
    # Self-controls: permutations invert; perturbations changed nonzero inputs;
    # owned native arrays/metrics are exact; and loss accounting is non-vacuous.
    np.testing.assert_array_equal(perm[inv], np.arange(mesh.nCells))
    assert all(min(t["changed_inputs"]) > 0 for t in trials)
    assert all(np.isfinite(a).all() for a in arrays.values())
    assert summary["serial_worst_gradient"] != 0
    np.savez(outdir / f"stable-rank{rank}.npz", **arrays)
    (outdir / f"stable-rank{rank}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("STABLE_MEASUREMENT", json.dumps(summary), flush=True)
