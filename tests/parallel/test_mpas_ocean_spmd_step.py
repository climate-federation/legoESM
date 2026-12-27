"""MPAS/Voronoi OCEAN SPMD step (``voronoi_spmd_ocean``) vs the serial step.

The serial reference is ``MPASOceanModel._step_impl`` on the SAME reordered +
padded global mesh, so the only thing under test is the sharding: ppermute halo
fill, in-step stage-frontier refreshes (cells / edges / both / vertices),
owned-masked psum reductions (eta-floor redistribution, conservation fixer,
implicit PCG), and the forcing-leaf routing (traced per-cell leaves ride the
entry pack; concrete sponge references are localised once).

Non-vacuity: ``test_halo_nostage_breaks_parity`` runs the SAME comparison with
the halo staging switched off (``LEGOESM_MPAS_HALO_NOSTAGE=1`` — a documented
measurement-only knob that skips the ppermute rounds) and requires the parity
to FAIL, so a regression that silently stops exchanging halos cannot pass.

Needs 4 CPU devices: ``XLA_FLAGS=--xla_force_host_platform_device_count=4``;
x64 (the re-association floor is ~1e-13 relative there).
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

N_DEV = 4


@pytest.fixture(autouse=True)
def _fp64_policy():
    """x64 parity needs the fp64 PRECISION POLICY too: under the default
    policy the equation of state computes in float32 (density good to ~1e-7),
    and the step then differs by eta ~1e-5 between two compilations of the
    SAME code (jit vs eager, 1 step), so a 3e-10 bar only held while the
    sharded and serial programs happened to compile alike. Under fp64 the
    jit-vs-eager gap is ~1e-14 (measured 2026-09-26)."""
    from legoesm.core.precision import (
        PrecisionPolicy, get_policy, resolve_dtype, set_policy)
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    assert resolve_dtype("equation_of_state", "compute") == jnp.float64
    yield
    set_policy(prev)


def _need_devices(n):
    if len(jax.devices()) < n:
        pytest.skip(f"need {n} devices (XLA_FLAGS=--xla_force_host_platform_device_count={n})")


def _build(config_kwargs, *, nlev=4, n_dev=N_DEV, level=2, partial_cells=False):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.freshwater import FreshwaterForcing
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from legoesm.ocean.sponge import SpongeForcing
    from legoesm.ocean.state import OceanSurfaceForcing
    from legoesm.ocean.vertical import create_ocean_z_star
    from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
    from legoesm.parallel.voronoi_spmd_ocean import mask_padded_cells

    mesh0 = create_voronoi_mesh(level)
    n_real = mesh0.nCells
    mesh = reorder_voronoi_for_sharding(mesh0, n_dev, edge_order="block")
    z = create_ocean_z_star(n_levels=nlev, H_max=4000.0)
    config = MPASOceanConfig(**config_kwargs)
    state = rest_state_mpas_ocean(mesh, z, H_max=4000.0)
    state = mask_padded_cells(state, n_real)
    rng = np.random.default_rng(7)
    m = np.asarray(state.land_mask.data)
    if partial_cells:
        # variable bathymetry -> the coordinate carries PER-CELL statics
        # (h_partial, bottom_level, is_active): the case job 27326448 hit
        from legoesm.ocean.vertical import create_partial_cell_coordinate
        H = np.asarray(state.H_bathy.data) * (0.4 + 0.6 * rng.random(mesh.nCells)) * m
        state = state._replace(H_bathy=state.H_bathy.replace(data=jnp.asarray(H)))
        z = create_partial_cell_coordinate(z, jnp.asarray(H))
    model = MPASOceanModel(mesh, z, config)
    em = m[np.asarray(mesh.cellsOnEdge[0])] * m[np.asarray(mesh.cellsOnEdge[1])]
    state = state._replace(
        u=state.u.replace(data=jnp.asarray(
            0.05 * rng.standard_normal(state.u.data.shape) * em[:, None])),
        T=state.T.replace(data=state.T.data + jnp.asarray(
            0.5 * rng.standard_normal(state.T.data.shape) * m[:, None])),
        S=state.S.replace(data=state.S.data + jnp.asarray(
            0.05 * rng.standard_normal(state.S.data.shape) * m[:, None])),
        eta=state.eta.replace(data=jnp.asarray(
            0.02 * rng.standard_normal(state.eta.data.shape) * m)),
    )
    nC = mesh.nCells
    fw = FreshwaterForcing(
        precip=jnp.asarray(1e-5 * rng.random(nC) * m),
        evap=jnp.asarray(1e-5 * rng.random(nC) * m),
        runoff=jnp.asarray(1e-6 * rng.random(nC) * m),
        ice_fw=jnp.zeros(nC),
        restoring=jnp.zeros(nC),
    )
    sf = OceanSurfaceForcing(
        sw_down=jnp.asarray(200.0 * rng.random(nC) * m),
        q_net=jnp.asarray(50.0 * rng.standard_normal(nC) * m),
        tau_x=jnp.asarray(0.1 * rng.standard_normal(nC) * m),
        tau_y=jnp.asarray(0.1 * rng.standard_normal(nC) * m),
    )
    lat = np.degrees(np.asarray(mesh.latCell))
    gamma = np.where(np.abs(lat) > 60.0, 1.0 / (5 * 86400.0), 0.0) * m
    sp = SpongeForcing(
        gamma=jnp.asarray(gamma),
        T_ref=np.asarray(state.T.data),          # concrete -> localised path
        S_ref=np.asarray(state.S.data),
    )
    return mesh, n_real, model, state, (fw, sf, sp)


def _run_serial(model, state, forcing, dt, n):
    fw, sf, sp = forcing

    @jax.jit
    def _one(st):
        return model._step_impl(st, dt, freshwater=fw, surface_forcing=sf, sponge=sp)

    for _ in range(n):
        state = _one(state)
    return state


def _run_spmd(model, mesh, n_real, state, forcing, dt, n, n_dev=N_DEV,
              halo_depth=None, relabel_depth=None, **step_kw):
    from legoesm.parallel.voronoi_spmd_ocean import (
        build_mpas_ocean_spmd_layout,
        gather_state_mpas_ocean_spmd,
        make_sharded_mpas_ocean_step,
        shard_state_mpas_ocean_spmd,
    )
    fw, sf, sp = forcing
    kw = {} if halo_depth is None else {"halo_depth": halo_depth}
    layout = build_mpas_ocean_spmd_layout(
        mesh, n_dev, n_cells_real=n_real,
        tracer_advection=model.config.tracer_advection,
        nlev=state.T.data.shape[1], **kw)
    if relabel_depth is not None:   # mutation: claim rings the layout lacks
        layout = layout._replace(halo_depth=relabel_depth)
    step = make_sharded_mpas_ocean_step(model, layout, **step_kw)
    st = shard_state_mpas_ocean_spmd(state, layout)
    fw_s = jax.tree.map(lambda x: jax.device_put(x, layout.cell_sharding), fw)
    sf_s = jax.tree.map(lambda x: jax.device_put(x, layout.cell_sharding), sf)
    sp_s = sp._replace(gamma=jax.device_put(sp.gamma, layout.cell_sharding))

    @jax.jit
    def _one(s, fw_, sf_, gamma_):
        return step(s, dt, freshwater=fw_, surface_forcing=sf_,
                    sponge=sp_s._replace(gamma=gamma_))

    for _ in range(n):
        st = _one(st, fw_s, sf_s, sp_s.gamma)
    out = gather_state_mpas_ocean_spmd(st, layout, to_host=True)
    return out, layout


def _compare(ref, got, n_real, mesh):
    m = np.asarray(ref.land_mask.data)[:n_real] > 0.5
    em = (np.asarray(ref.land_mask.data)[np.asarray(mesh.cellsOnEdge[0])]
          * np.asarray(ref.land_mask.data)[np.asarray(mesh.cellsOnEdge[1])]) > 0.5
    worst = {}
    for name in ("T", "S", "eta", "w"):
        a = np.asarray(getattr(ref, name).data)[:n_real][m]
        b = np.asarray(getattr(got, name).data)[:n_real][m]
        worst[name] = (float(np.max(np.abs(a - b))), float(np.max(np.abs(a))))
    a = np.asarray(ref.u.data)[em]
    b = np.asarray(got.u.data)[em]
    worst["u"] = (float(np.max(np.abs(a - b))), float(np.max(np.abs(a))))
    assert all(np.isfinite([v for pair in worst.values() for v in pair])), worst
    return worst


# Absolute agreement floors per field (x64), from the 2026-09-08 measurement
# on this fixture (3 steps): SPMD-vs-serial(jit) T 3.3e-10, S 8.5e-10,
# eta 7e-17 (explicit) / 2e-11 (implicit_cn: fixed-M distributed PCG vs stock
# CG, both at 1e-10 tolerance), w 1.9e-11, u 1.7e-12; IDENTICAL at 2 and 4
# devices, so it does not scale with partition boundaries.  The CONTROL
# serial-jit-vs-serial-EAGER (no sharding at all) differs by T 4.9e-9,
# S 3.8e-9, eta 1.5e-6, u 1.1e-6 — the model's own XLA re-association floor,
# an order of magnitude ABOVE the SPMD gap.  A halo defect lands at
# O(1e-3..1) (the nostage control below); the vertex lane has its own
# global-id probe (test_vertex_lane_restores_global_ids).
_ATOL = {"T": 2e-9, "S": 5e-9, "eta": 1e-10, "w": 1e-10, "u": 1e-10}


_CASES = {
    "explicit_fixer": dict(use_conservation_fixer=True, n_barotropic_substeps=10,
                           normalize_freshwater=True),
    "partial_cells_fixer": dict(use_conservation_fixer=True, n_barotropic_substeps=10,
                                _partial_cells=True),
    "implicit_superbee_del4": dict(
        barotropic_solver="implicit_cn", tracer_advection="superbee",
        K_zeta_bih=1.0e13, n_barotropic_substeps=10),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_spmd_matches_serial(case):
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    kw = dict(_CASES[case])
    partial = bool(kw.pop("_partial_cells", False))
    mesh, n_real, model, state, forcing = _build(kw, partial_cells=partial)
    dt = 300.0
    ref = _run_serial(model, state, forcing, dt, 3)
    try:
        got, layout = _run_spmd(model, mesh, n_real, state, forcing, dt, 3)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    worst = _compare(ref, got, n_real, mesh)
    bad = {k: v for k, v in worst.items() if v[0] > _ATOL[k]}
    assert not bad, (bad, worst)
    # the pads stayed land and the owned rows really came from 4 devices
    assert layout.n_devices == N_DEV
    assert np.all(np.asarray(got.land_mask.data)[n_real:] == 0)


@pytest.mark.parametrize("cut", [False, True], ids=["zstar", "cut"])
def test_friction_heat_crosses_the_partition(cut):
    """Water at 0 degC without forcing warms by friction alone: the heat of a
    face between two devices lands on both its cells, the same as serially."""
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    mesh, n_real, model, state, forcing = _build(
        dict(eos="linear", A_h=5e6, A_v=1.0, bottom_drag_r=0.05, K_v=0.0,
             use_conservation_fixer=False), partial_cells=cut)
    forcing = jax.tree.map(jnp.zeros_like, forcing)
    state = state._replace(
        T=state.T.replace(data=jnp.zeros_like(state.T.data)),
        S=state.S.replace(data=jnp.full_like(state.S.data, 35.0)))
    ref = _run_serial(model, state, forcing, 300.0, 3)
    try:
        got, _ = _run_spmd(model, mesh, n_real, state, forcing, 300.0, 3)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    a, b = np.asarray(ref.T.data)[:n_real], np.asarray(got.T.data)[:n_real]
    assert a.max() > 1e-9                     # K: friction did warm the water
    np.testing.assert_allclose(b, a, rtol=0.0, atol=1e-6 * a.max())


def test_single_precision_keeps_the_salt_on_devices():
    """The rounding of a cell (``S_lo``) stays with the device that owns it:
    without the slots three steps change the global salt by 1e-10 of itself."""
    _need_devices(N_DEV)
    from legoesm.core.precision import PrecisionPolicy, set_policy
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    from legoesm.ocean.tracer_remainder import seeded, whole
    from legoesm.ocean.vertical import compute_layer_thickness
    set_policy(PrecisionPolicy.fp32())
    mesh, n_real, model, state, forcing = _build(dict(use_conservation_fixer=False))
    forcing = jax.tree.map(jnp.zeros_like, forcing)
    state = seeded(jax.tree.map(
        lambda x: x.astype(jnp.float32) if x.dtype == jnp.float64 else x, state))
    try:
        got, _ = _run_spmd(model, mesh, n_real, state, forcing, 300.0, 3)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)

    def salt(s):
        h = compute_layer_thickness(*(jnp.asarray(x.data, jnp.float64) for x in (s.eta, s.H_bathy)),
                                    model.z_coord, min_water_column_m=model.config.min_water_column_m)
        return float(jnp.sum(jnp.asarray(mesh.areaCell, jnp.float64)[:, None]
                             * s.land_mask.data[:, None] * h * whole(s).S.data))

    assert got.S.data.dtype == np.float32 and np.any(np.asarray(got.S_lo.data) != 0.0)
    lost = salt(got._replace(S_lo=got.S_lo.replace(data=0 * got.S_lo.data))) / salt(state) - 1.0
    assert abs(salt(got) / salt(state) - 1.0) < 1e-13 < 1e-11 < abs(lost), lost


def test_spmd_matches_serial_3_devices_uneven_vertex_blocks():
    """3 devices: 162 cells split 54/54/54 (no cell pads) while the 320
    vertices do NOT divide — the vertex lane must follow the mesh's incident-
    cell ownership, not an equal split.  del4 (vertex consumer) on."""
    _need_devices(3)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    kw = _CASES["implicit_superbee_del4"]
    mesh, n_real, model, state, forcing = _build(kw, n_dev=3)
    dt = 300.0
    ref = _run_serial(model, state, forcing, dt, 3)
    try:
        got, layout = _run_spmd(model, mesh, n_real, state, forcing, dt, 3, n_dev=3)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    assert layout.n_cells % 3 == 0 and mesh.nVertices % 3 != 0
    worst = _compare(ref, got, n_real, mesh)
    bad = {k: v for k, v in worst.items() if v[0] > _ATOL[k]}
    assert not bad, (bad, worst)


def test_vertex_lane_restores_global_ids():
    """Direct gate for the vertex ppermute schedule: owned vertices seeded with
    their global id, everything else with -1; after the lane runs every LOCAL
    vertex slot on every device carries its global id (padding slots stay -1).
    A dropped / mis-addressed vertex exchange leaves -1s or wrong ids."""
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
    from legoesm.parallel.voronoi_spmd_ocean import (
        build_mpas_ocean_spmd_layout, spmd_vertex_refresh_probe,
    )
    mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(2), N_DEV, edge_order="block")
    try:
        layout = build_mpas_ocean_spmd_layout(mesh, N_DEV, nlev=1)
        assert layout.vppermute_perms, "fixture has no vertex exchange"
        seed = np.full((N_DEV, layout.max_lv), -1.0)
        for d in range(N_DEV):
            lv = layout.local_vertices[d]
            owned = layout.vertex_owner[lv] == d
            seed[d, :len(lv)][owned] = lv[owned]
        # every device must be missing something before the lane runs
        assert all(np.any(seed[d, :len(layout.local_vertices[d])] < 0) for d in range(N_DEV))
        out = spmd_vertex_refresh_probe(layout, seed)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    for d in range(N_DEV):
        lv = layout.local_vertices[d]
        np.testing.assert_array_equal(out[d, :len(lv)], lv.astype(float))


def test_halo_nostage_breaks_parity(monkeypatch):
    """Non-vacuity: with the halo staging skipped (the ppermute rounds never
    run) the SAME comparison must FAIL by orders of magnitude — otherwise the
    parity tests could pass without exchanging halos."""
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    kw = _CASES["explicit_fixer"]
    mesh, n_real, model, state, forcing = _build(kw)
    dt = 300.0
    ref = _run_serial(model, state, forcing, dt, 3)
    monkeypatch.setenv("LEGOESM_MPAS_HALO_NOSTAGE", "1")
    try:
        got, _ = _run_spmd(model, mesh, n_real, state, forcing, dt, 3)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    worst = _compare(ref, got, n_real, mesh)
    assert max(v[0] / _ATOL[k] for k, v in worst.items()) > 1e3, worst


def test_spmd_matches_serial_ico4_eight_steps():
    """Larger mesh (2562 cells), 8 steps, del4 + superbee + implicit: a
    partition with more seams and a longer window than the ico2 fixture, so a
    ring-3 stale-halo consumer that the small mesh cannot excite would show up
    as an error GROWING with steps (GLM review D1).

    Measured 2026-09-08 (x64): SPMD-vs-serial(jit) T 1.4e-9, S 5.0e-9,
    eta 7e-11, w 4.5e-11, u 1.7e-11 — the SAME at 2 and 4 devices; the
    serial-jit-vs-serial-EAGER control on this fixture is T 4.0e-7, S 6.9e-9,
    eta 1.5e-4, u 6.9e-6, i.e. the SPMD gap sits below the model's own
    re-association floor.  Tolerances = ~3x the measured SPMD gap."""
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    kw = _CASES["implicit_superbee_del4"]
    mesh, n_real, model, state, forcing = _build(kw, level=4)
    dt = 300.0
    ref = _run_serial(model, state, forcing, dt, 8)
    try:
        got, _ = _run_spmd(model, mesh, n_real, state, forcing, dt, 8)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    worst = _compare(ref, got, n_real, mesh)
    atol = {"T": 5e-9, "S": 2e-8, "eta": 3e-10, "w": 2e-10, "u": 1e-10}
    bad = {k: v for k, v in worst.items() if v[0] > atol[k]}
    assert not bad, (bad, worst)


def test_refusals():
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from legoesm.parallel.voronoi_spmd_ocean import (
        build_mpas_ocean_spmd_layout,
        refuse_unsupported_spmd_config,
    )
    with pytest.raises(NotImplementedError, match="use_baroclinic_rho_ref"):
        refuse_unsupported_spmd_config(MPASOceanConfig(use_baroclinic_rho_ref=True))
    with pytest.raises(NotImplementedError, match="tracer_dt_level_ratio"):
        refuse_unsupported_spmd_config(
            MPASOceanConfig(tracer_dt_level_ratio=(1.0, 1.0, 2.0, 4.0)))
    # unprepared (unpadded) mesh is refused before any device work
    mesh = create_voronoi_mesh(1)
    if mesh.nCells % 3:
        with pytest.raises(ValueError, match="not\\s+padded"):
            build_mpas_ocean_spmd_layout(mesh, 3)


def test_cfl_check_ignores_padded_edges():
    """Padded ghost edges (dcEdge=1 m) must not trip the barotropic CFL check."""
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star
    from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
    mesh0 = create_voronoi_mesh(2)
    # 480 edges: divisible by 4 (no edge pads) but not by 7 -> ghost edges exist
    mesh = reorder_voronoi_for_sharding(mesh0, 7, edge_order="owner")
    assert mesh.nEdges > mesh0.nEdges, "fixture must actually pad edges"
    z = create_ocean_z_star(n_levels=3)
    cfl_pad = MPASOceanModel(mesh, z, MPASOceanConfig()).check_barotropic_cfl(300.0)
    cfl_ref = MPASOceanModel(mesh0, z, MPASOceanConfig()).check_barotropic_cfl(300.0)
    assert np.isclose(cfl_pad, cfl_ref, rtol=1e-12)


# --- global-polynomial preconditioner ("gpoly") ------------------------------
# gpoly is partition-independent, so at a SMALL M — where the preconditioner
# still shapes the answer — the 4-device result must equal the SAME SPMD solve
# on 2 devices (same reordered mesh and inputs; different seams) to the
# re-association floor. (The layout refuses a 1-device mesh.) A ring-validity error in the
# redundant halo evaluation (too few rings, stale coefficients, edge depth)
# changes the answer on partition seams and breaks this. (The serial model
# keeps stock CG to tolerance, so it is not the reference here.)
_GPOLY = dict(barotropic_solver="implicit_cn", tracer_advection="superbee",
              K_zeta_bih=1.0e13, n_barotropic_substeps=10,
              barotropic_implicit_pcg_precond="gpoly",
              barotropic_implicit_pcg_variant="standard",
              barotropic_implicit_pcg_fixed_iters=3)

# At 300 s on ico4 the Helmholtz is ~identity and 3 iterations converge
# whatever the preconditioner, which made the parity test blind to it.
_GPOLY_DT = 3600.0


def _gpoly_pair(n_dev, sweeps=4, variant="standard", **spmd_kw):
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    from legoesm.ocean.mpas_config import halo_depth_for_config
    # level 4 (2562 cells): on the ico2 fixture two rings already reach ~85%
    # of the mesh, so a missing ring could not show.
    mesh, n_real, model, state, forcing = _build(
        dict(_GPOLY, barotropic_implicit_pcg_poly_sweeps=sweeps,
             barotropic_implicit_pcg_variant=variant), n_dev=n_dev,
        level=4)
    spmd_kw.setdefault("halo_depth", halo_depth_for_config(model.config))
    try:
        ref, _ = _run_spmd(model, mesh, n_real, state, forcing, _GPOLY_DT, 3, n_dev=2,
                           halo_depth=halo_depth_for_config(model.config))
        got, layout = _run_spmd(model, mesh, n_real, state, forcing, _GPOLY_DT, 3, n_dev=n_dev, **spmd_kw)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    return _compare(ref, got, n_real, mesh), layout


@pytest.mark.parametrize("variant", ["standard", "single_reduce"])
@pytest.mark.parametrize("n_dev", [3, 4])
def test_gpoly_spmd_partition_independent_at_small_m(n_dev, variant):
    """gpoly x M with the default "standard" recurrence (owner decision
    2026-10-02) and the opt-in "single_reduce": 3 or 4 devices vs 2."""
    _need_devices(n_dev)
    worst, layout = _gpoly_pair(n_dev, variant=variant)
    assert layout.halo_depth == 2      # K=4 fits the historical depth
    bad = {k: v for k, v in worst.items() if v[0] > _ATOL[k]}
    assert not bad, (bad, worst)


def test_gpoly_six_sweeps_needs_depth_four():
    """The depth rule (K-2) beyond the default: K=6 builds depth 4."""
    _need_devices(N_DEV)
    worst, layout = _gpoly_pair(N_DEV, sweeps=6)
    assert layout.halo_depth == 4
    bad = {k: v for k, v in worst.items() if v[0] > _ATOL[k]}
    assert not bad, (bad, worst)


@pytest.mark.parametrize("sweeps", [4, 6])
def test_gpoly_short_halo_breaks_parity(sweeps):
    """Non-vacuity: a layout one ring shallower than the rule, relabelled to
    pass the guard, leaves the redundant sweeps one ring short; the same
    comparison must then fail by orders of magnitude (measured eta 1e-3 m
    at K=4 depth 1, 2e-5 m at K=6 depth 3)."""
    _need_devices(N_DEV)
    need = max(2, sweeps - 2)
    worst, _ = _gpoly_pair(N_DEV, sweeps=sweeps, halo_depth=need - 1,
                           relabel_depth=need)
    assert max(v[0] / _ATOL[k] for k, v in worst.items()) > 1e3, worst


def test_gpoly_refuses_shallow_halo():
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    mesh, n_real, model, state, forcing = _build(dict(_GPOLY))
    with pytest.raises(ValueError, match="needs a layout halo_depth of >= 2"):
        try:
            _run_spmd(model, mesh, n_real, state, forcing, 300.0, 1, halo_depth=1)
        finally:
            set_halo_backend("local")
            set_spmd_mesh(None)


def test_poly_unchanged_by_deeper_halo():
    """The block-local preconditioner on a depth-4 layout: same
    parity against serial as on depth 2 (the deeper halo changes nothing
    else in the step)."""
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    kw = dict(_CASES["implicit_superbee_del4"], barotropic_implicit_pcg_precond="poly",
              barotropic_implicit_pcg_variant="single_reduce",
              barotropic_implicit_pcg_fixed_iters=20)
    mesh, n_real, model, state, forcing = _build(kw)
    ref = _run_serial(model, state, forcing, 300.0, 3)
    try:
        got, layout = _run_spmd(model, mesh, n_real, state, forcing, 300.0, 3, halo_depth=4)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    assert layout.halo_depth == 4
    worst = _compare(ref, got, n_real, mesh)
    bad = {k: v for k, v in worst.items() if v[0] > _ATOL[k]}
    assert not bad, (bad, worst)


def test_gpoly_sharded_gradient_matches_finite_difference():
    """Reverse mode through the sharded fixed-M gpoly solve with the standard
    recurrence (the SPMD default since 2026-10-02): d/ds sum(eta^2) after one
    step from s * eta0 vs a central difference.  Padding edges (dvEdge = 0) made this NaN before the
    del2 divisor guard."""
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    from legoesm.ocean.mpas_config import halo_depth_for_config
    from legoesm.parallel.voronoi_spmd_ocean import (
        build_mpas_ocean_spmd_layout, make_sharded_mpas_ocean_step, shard_state_mpas_ocean_spmd)
    mesh, n_real, model, state, (fw, sf, sp) = _build(dict(_GPOLY), level=3)
    try:
        layout = build_mpas_ocean_spmd_layout(
            mesh, N_DEV, n_cells_real=n_real, tracer_advection="superbee",
            nlev=state.T.data.shape[1],
            halo_depth=halo_depth_for_config(model.config))
        step = make_sharded_mpas_ocean_step(model, layout)
        st = shard_state_mpas_ocean_spmd(state, layout)
        put = lambda x: jax.device_put(x, layout.cell_sharding)  # noqa: E731
        fw_s, sf_s = jax.tree.map(put, fw), jax.tree.map(put, sf)
        sp_s = sp._replace(gamma=put(sp.gamma))

        def loss(s):
            out = step(st._replace(eta=st.eta.replace(data=st.eta.data * s)),
                       _GPOLY_DT, freshwater=fw_s, surface_forcing=sf_s,
                       sponge=sp_s)
            return jnp.sum(out.eta.data ** 2)

        g = float(jax.jit(jax.grad(loss))(1.0))
        h = 1e-4
        fd = (float(jax.jit(loss)(1.0 + h))
              - float(jax.jit(loss)(1.0 - h))) / (2 * h)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    assert np.isfinite(g) and g != 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-6)


def test_single_device_ignores_gpoly():
    """One device keeps the stock CG solve to tolerance whatever the
    preconditioner (owner decision 2026-10-02): gpoly and poly give the
    bit-identical serial step."""
    out = {}
    for pc in ("gpoly", "poly"):
        mesh, n_real, model, state, forcing = _build(
            dict(_GPOLY, barotropic_implicit_pcg_precond=pc), level=3)
        out[pc] = np.asarray(_run_serial(model, state, forcing, _GPOLY_DT, 1).eta.data)
    np.testing.assert_array_equal(out["gpoly"], out["poly"])


# --- deep-halo Jacobi PCG ("single_reduce_deep") ---------------------------
_DEEP_BASE = dict(barotropic_solver="implicit_cn", n_barotropic_substeps=10,
                  barotropic_implicit_pcg_precond="jacobi",
                  barotropic_implicit_pcg_fixed_iters=7)
# 7 iterations at dt = 1800 s, NOT converged: at dt = 300 s Jacobi PCG
# converges in a few iterations and washes a stale-halo defect down to the
# solve tolerance (measured: claiming 4 or 30 rings moved eta by only
# 3.6e-12 / 8.5e-12, identical at 7 and 20 iterations), so the parity and its
# mutation controls run where the iterates still differ materially.
_DEEP_DT = 1800.0


def _spmd_pair(variant, *, level=4, n=3, rings=None, monkeypatch=None):
    """SPMD state after ``n`` steps with the given PCG variant (optionally
    with the layout's certified ring count overridden)."""
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    import legoesm.parallel.voronoi_spmd_ocean as vso
    if rings is not None:
        monkeypatch.setattr(vso, "complete_cell_rings", lambda *a, **k: rings)
    mesh, n_real, model, state, forcing = _build(
        dict(_DEEP_BASE, barotropic_implicit_pcg_variant=variant), level=level)
    try:
        got, layout = _run_spmd(model, mesh, n_real, state, forcing, _DEEP_DT, n)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    return got, layout, mesh, n_real


def _owned_gap(a, b, n_real, mesh):
    return _compare(a, b, n_real, mesh)


def test_deep_halo_pcg_matches_per_iteration_exchange():
    """Same Jacobi PCG, same 7 iterations: exchanging (r, s) once every
    ``complete_cell_rings`` iterations and recomputing the halo must give the
    per-iteration-exchange result to round-off (the mesh is large enough that
    the certified rings do not cover a whole rank's neighbourhood)."""
    _need_devices(N_DEV)
    ref, lay_ref, mesh, n_real = _spmd_pair("single_reduce")
    got, lay, _, _ = _spmd_pair("single_reduce_deep")
    assert lay.complete_cell_rings == 3
    assert lay.max_lc < mesh.nCells, "halo covers the whole mesh: test vacuous"
    worst = _owned_gap(ref, got, n_real, mesh)
    print("parity", worst)
    atol = {"T": 1e-11, "S": 1e-11, "eta": 1e-12, "w": 1e-12, "u": 1e-12}
    bad = {k: v for k, v in worst.items() if v[0] > atol[k]}
    assert not bad, (bad, worst)


@pytest.mark.parametrize("rings", [4, 30])
def test_deep_halo_pcg_overclaimed_rings_break_parity(rings, monkeypatch):
    """Non-vacuity: claiming one ring more than the layout has (cadence 4), or
    so many that the loop never refreshes (r, s), must break the parity."""
    _need_devices(N_DEV)
    ref, _, mesh, n_real = _spmd_pair("single_reduce")
    got, lay, _, _ = _spmd_pair("single_reduce_deep", rings=rings,
                                monkeypatch=monkeypatch)
    assert lay.complete_cell_rings == rings
    worst = _owned_gap(ref, got, n_real, mesh)
    print("mutation", rings, worst)
    assert worst["eta"][0] > 1e-9, worst


def test_deep_halo_pcg_gradient_matches():
    """Reverse mode through the sharded step: d(sum eta_new^2)/d(eta_old)
    with the deep-halo solver equals the per-iteration-exchange gradient."""
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    from legoesm.parallel.voronoi_spmd_ocean import (
        build_mpas_ocean_spmd_layout, make_sharded_mpas_ocean_step,
        shard_state_mpas_ocean_spmd)
    grads = {}
    for variant in ("single_reduce", "single_reduce_deep"):
        mesh, n_real, model, state, (fw, sf, sp) = _build(
            dict(_DEEP_BASE, barotropic_implicit_pcg_variant=variant), level=4)
        try:
            layout = build_mpas_ocean_spmd_layout(
                mesh, N_DEV, n_cells_real=n_real, nlev=state.T.data.shape[1],
                tracer_advection=model.config.tracer_advection)
            step = make_sharded_mpas_ocean_step(model, layout)
            st = shard_state_mpas_ocean_spmd(state, layout)
            put = lambda x: jax.device_put(x, layout.cell_sharding)  # noqa: E731
            fw_s, sf_s = jax.tree.map(put, fw), jax.tree.map(put, sf)
            sp_s = sp._replace(gamma=put(sp.gamma))

            def loss(eta):
                out = step(st._replace(eta=st.eta.replace(data=eta)), _DEEP_DT,
                           freshwater=fw_s, surface_forcing=sf_s, sponge=sp_s)
                return jnp.sum(out.eta.data ** 2)

            g = jax.jit(jax.grad(loss))(st.eta.data)
            grads[variant] = np.asarray(jax.device_get(g))
        finally:
            set_halo_backend("local")
            set_spmd_mesh(None)
    a, b = grads["single_reduce"], grads["single_reduce_deep"]
    # Every row finite: padding edges (dvEdge = 0) once made the del2
    # momentum diffusion divide 0/0, NaN-ing the gradient at the first owned
    # cell of every rank that carries padding edges.
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), (
        np.flatnonzero(~np.isfinite(a)), np.flatnonzero(~np.isfinite(b)))
    assert np.max(np.abs(a)) > 0
    assert np.max(np.abs(a - b)) <= 1e-9 * np.max(np.abs(a)), (
        np.max(np.abs(a - b)), np.max(np.abs(a)))


# --- deep-halo Jacobi-scaled Chebyshev ("chebyshev_deep") -------------------
def test_chebyshev_deep_matches_per_iteration_exchange(monkeypatch):
    """Same Chebyshev iteration: exchanging (res, d) once every certified
    ring count equals exchanging before every matvec (rings forced to 1)."""
    _need_devices(N_DEV)
    ref, _, mesh, n_real = _spmd_pair("chebyshev_deep", rings=1,
                                      monkeypatch=monkeypatch)
    monkeypatch.undo()
    got, lay, _, _ = _spmd_pair("chebyshev_deep")
    assert lay.complete_cell_rings == 3
    assert lay.max_lc < mesh.nCells, "halo covers the whole mesh: test vacuous"
    worst = _owned_gap(ref, got, n_real, mesh)
    atol = {"T": 1e-11, "S": 1e-11, "eta": 1e-12, "w": 1e-12, "u": 1e-12}
    bad = {k: v for k, v in worst.items() if v[0] > atol[k]}
    assert not bad, (bad, worst)


@pytest.mark.parametrize("rings", [4, 30])
def test_chebyshev_deep_overclaimed_rings_break_parity(rings, monkeypatch):
    """Non-vacuity: a cadence longer than the certified rings must show."""
    _need_devices(N_DEV)
    ref, _, mesh, n_real = _spmd_pair("chebyshev_deep", rings=1,
                                      monkeypatch=monkeypatch)
    got, _, _, _ = _spmd_pair("chebyshev_deep", rings=rings,
                              monkeypatch=monkeypatch)
    worst = _owned_gap(ref, got, n_real, mesh)
    assert worst["eta"][0] > 1e-9, worst


def test_chebyshev_deep_converges_to_cg_solution():
    """Enough Chebyshev updates reach the converged CG answer."""
    _need_devices(N_DEV)
    sols = {}
    for variant in ("single_reduce", "chebyshev_deep"):
        sols[variant] = _spmd_pair_iters(variant, 200)
    ref, mesh, n_real = sols["single_reduce"]
    got = sols["chebyshev_deep"][0]
    worst = _owned_gap(ref, got, n_real, mesh)
    assert worst["eta"][0] <= 1e-9, worst


def _spmd_pair_iters(variant, iters):
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    mesh, n_real, model, state, forcing = _build(
        dict(_DEEP_BASE, barotropic_implicit_pcg_variant=variant,
             barotropic_implicit_pcg_fixed_iters=iters), level=4)
    try:
        got, _ = _run_spmd(model, mesh, n_real, state, forcing, _DEEP_DT, 2)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    return got, mesh, n_real


def test_chebyshev_deep_gradient_finite_and_matches_exchange_every_matvec(monkeypatch):
    """Reverse mode through the sharded step: the deep cadence gives the
    per-matvec-exchange gradient, and every row is finite."""
    _need_devices(N_DEV)
    import legoesm.parallel.voronoi_spmd_ocean as vso
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    grads = {}
    for rings in (1, None):
        if rings is not None:
            monkeypatch.setattr(vso, "complete_cell_rings", lambda *a, **k: rings)
        else:
            monkeypatch.undo()
        mesh, n_real, model, state, (fw, sf, sp) = _build(
            dict(_DEEP_BASE, barotropic_implicit_pcg_variant="chebyshev_deep"), level=4)
        try:
            layout = vso.build_mpas_ocean_spmd_layout(
                mesh, N_DEV, n_cells_real=n_real, nlev=state.T.data.shape[1],
                tracer_advection=model.config.tracer_advection)
            step = vso.make_sharded_mpas_ocean_step(model, layout)
            st = vso.shard_state_mpas_ocean_spmd(state, layout)
            put = lambda x: jax.device_put(x, layout.cell_sharding)  # noqa: E731
            fw_s, sf_s = jax.tree.map(put, fw), jax.tree.map(put, sf)
            sp_s = sp._replace(gamma=put(sp.gamma))

            def loss(eta):
                out = step(st._replace(eta=st.eta.replace(data=eta)), _DEEP_DT,
                           freshwater=fw_s, surface_forcing=sf_s, sponge=sp_s)
                return jnp.sum(out.eta.data ** 2)

            grads[rings] = np.asarray(jax.device_get(jax.jit(jax.grad(loss))(st.eta.data)))
        finally:
            set_halo_backend("local")
            set_spmd_mesh(None)
    a, b = grads[1], grads[None]
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    assert np.max(np.abs(a)) > 0
    assert np.max(np.abs(a - b)) <= 1e-9 * np.max(np.abs(a))


def test_chebyshev_deep_refusals():
    from legoesm.ocean.dynamics.barotropic_common import solve_helmholtz_implicit
    x = jnp.ones(4)
    kw = dict(distributed=True, fixed_iters=3, residual_tol=1e-10,
              stock_cg_tol=1e-10, stock_cg_maxiter=10)
    with pytest.raises(ValueError, match="deep_halo"):
        solve_helmholtz_implicit(lambda v: v, x, lambda v: v, x,
                                 pcg_variant="chebyshev_deep", dot_weight=x, **kw)
    with pytest.raises(ValueError, match="dot_weight"):
        solve_helmholtz_implicit(lambda v: v, x, lambda v: v, x,
                                 pcg_variant="chebyshev_deep",
                                 deep_halo=(lambda *f: f, x, 3), **kw)


def test_chebyshev_deep_refuses_poly_preconditioner():
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    mesh, n_real, model, state, forcing = _build(dict(
        _DEEP_BASE, barotropic_implicit_pcg_precond="poly",
        barotropic_implicit_pcg_variant="chebyshev_deep"))
    try:
        with pytest.raises(NotImplementedError, match="pointwise"):
            _run_spmd(model, mesh, n_real, state, forcing, 300.0, 1)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)


def test_complete_cell_rings_counts_local_stencils():
    """3 rings on the production-shaped layout (halo depth 2 + two closure
    passes); dropping one local edge of a ring-1 cell lowers it to 0."""
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel.sharded_dynamics import build_voronoi_partition_infra
    from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
    from legoesm.parallel.voronoi_spmd_ocean import complete_cell_rings
    mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(4), N_DEV, edge_order="block")
    parts = build_voronoi_partition_infra(mesh, N_DEV, halo_depth=2)[7]
    assert complete_cell_rings(mesh, parts) == 3
    p = parts[0]
    coe = np.asarray(mesh.cellsOnEdge)
    owned = set(np.asarray(p.local_cells[:p.n_owned_cells]).tolist())
    le = np.asarray(p.local_edges)
    # a local edge between an owned cell and a ring-1 cell (owned or halo:
    # under the block edge order rank 0 owns all of its boundary edges)
    k = next(i for i in range(len(le))
             if (int(coe[0, le[i]]) in owned) != (int(coe[1, le[i]]) in owned))
    parts[0] = p._replace(local_edges=np.delete(le, k))
    assert complete_cell_rings(mesh, parts) == 0


def test_complete_cell_rings_mpi_partition_is_one():
    """The MPI-per-rank partition (2-ring halo, edges kept when ONE cell is
    local, no closure) certifies exactly 1 ring: ring-2 cells have edges
    whose far cell is not local."""
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel.voronoi_partition import (
        complete_cell_rings, partition_voronoi_mesh)
    mesh = create_voronoi_mesh(4)
    parts = [partition_voronoi_mesh(mesh, N_DEV, r, method="geometric", halo_depth=2)
             for r in range(N_DEV)]
    assert complete_cell_rings(mesh, parts) == 1


def test_deep_halo_pcg_refusals():
    """Selecting the deep variant where it cannot be exact is loud."""
    from legoesm.ocean.dynamics.barotropic_common import solve_helmholtz_implicit
    x = jnp.ones(4)
    kw = dict(distributed=True, fixed_iters=3, residual_tol=1e-10,
              stock_cg_tol=1e-10, stock_cg_maxiter=10, dot_weight=x)
    with pytest.raises(ValueError, match="deep_halo"):
        solve_helmholtz_implicit(lambda v: v, x, lambda v: v, x,
                                 pcg_variant="single_reduce_deep", **kw)
    for variant in ("single_reduce", "standard"):
        with pytest.raises(ValueError, match="deep_halo"):
            solve_helmholtz_implicit(lambda v: v, x, lambda v: v, x,
                                     pcg_variant=variant,
                                     deep_halo=(lambda *f: f, x, 3), **kw)


def test_deep_halo_pcg_refuses_poly_preconditioner():
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    mesh, n_real, model, state, forcing = _build(dict(
        _DEEP_BASE, barotropic_implicit_pcg_precond="poly",
        barotropic_implicit_pcg_variant="single_reduce_deep"))
    try:
        with pytest.raises(NotImplementedError, match="pointwise"):
            _run_spmd(model, mesh, n_real, state, forcing, 300.0, 1)
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)


def test_land_fill_band_capacity_matches_the_full_fill():
    """The sharded step with the run's land mask (land fill swept over the
    coastal band only, capacity from the mask) equals the all-cells fill, and
    the capacity is a real restriction (0 < K < local cells).  To rounding: the
    two programs are compiled apart and XLA fuses the velocity update
    differently (8 of 2320 edges off by at most 7e-18 m/s; bit for bit with
    ``--xla_disable_hlo_passes=fusion``).  A missed cell is off by O(1)."""
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    from legoesm.parallel.voronoi_spmd_ocean import (
        build_mpas_ocean_spmd_layout, make_sharded_mpas_ocean_step)
    mesh, n_real, model, state, forcing = _build({})
    # Widen the land (the default polar caps are too small to hold cells
    # three edges inland, so a band missing its last pass would go unseen).
    lat = np.abs(np.degrees(np.asarray(mesh.latCell)))
    mask = jnp.asarray(np.asarray(state.land_mask.data) * (lat < 45.0))
    state = state._replace(land_mask=state.land_mask.replace(data=mask))
    try:
        full, layout = _run_spmd(model, mesh, n_real, state, forcing, 300.0, 3)
        band, _ = _run_spmd(model, mesh, n_real, state, forcing, 300.0, 3,
                            land_mask=mask)
        cap = make_sharded_mpas_ocean_step(
            model, build_mpas_ocean_spmd_layout(mesh, N_DEV, n_cells_real=n_real,
                                                tracer_advection=model.config.tracer_advection, nlev=4),
            land_mask=mask).land_fill_band_capacity
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
    assert 0 < cap < layout.max_lc, (cap, layout.max_lc)
    for f in ("u", "T", "S", "eta", "w"):
        a, b = np.asarray(getattr(full, f).data), np.asarray(getattr(band, f).data)
        np.testing.assert_allclose(b, a, rtol=0.0, atol=1e-14 * np.abs(a).max(), err_msg=f)


def test_spmd_step_accepts_traced_dt_without_recompiling():
    """``make_sharded_mpas_ocean_step`` passes ``dt`` as a 0-D scalar array
    rather than calling ``float(dt)`` in its cache key, so calling inside
    ``jax.jit`` / ``jax.lax.scan`` with a traced ``dt`` works cleanly."""
    _need_devices(N_DEV)
    from legoesm.grids.halo import set_halo_backend, set_spmd_mesh
    from legoesm.parallel.voronoi_spmd_ocean import (
        build_mpas_ocean_spmd_layout,
        make_sharded_mpas_ocean_step,
        shard_state_mpas_ocean_spmd,
    )
    mesh, n_real, model, state, forcing = _build({})
    fw, sf, sp = forcing
    try:
        layout = build_mpas_ocean_spmd_layout(
            mesh, N_DEV, n_cells_real=n_real, tracer_advection=model.config.tracer_advection,
            nlev=state.T.data.shape[1],
        )
        step = make_sharded_mpas_ocean_step(model, layout)
        st = shard_state_mpas_ocean_spmd(state, layout)
        fw_s = jax.tree.map(lambda x: jax.device_put(x, layout.cell_sharding), fw)
        sf_s = jax.tree.map(lambda x: jax.device_put(x, layout.cell_sharding), sf)
        sp_s = sp._replace(gamma=jax.device_put(sp.gamma, layout.cell_sharding))

        @jax.jit
        def _step_traced_dt(s, dt_traced, aux):
            return step(s, dt_traced, aux=aux, freshwater=fw_s,
                        surface_forcing=sf_s, sponge=sp_s)

        out1 = _step_traced_dt(st, jnp.asarray(300.0), step.aux)
        out2 = _step_traced_dt(st, jnp.asarray(150.0), step.aux)
        assert jnp.all(jnp.isfinite(out1.T.data))
        assert jnp.all(jnp.isfinite(out2.T.data))
    finally:
        set_halo_backend("local")
        set_spmd_mesh(None)
