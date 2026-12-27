"""The cube ocean barotropic on the FV3 duo core (``barotropic_staggering=
"fv3_duo"``, :mod:`legoesm.ocean.dynamics.barotropic_duo`).

Replaces the legacy-SW tests ``test_fv3sw_barotropic.py`` /
``test_fv3edge_barotropic.py`` property for property:

* zonal free surface stays zonal under the barotropic core (was: fv3sw core);
* the matrix configures the cube ocean with the duo barotropic, never a_grid,
  and the retired legacy names are refused (was: fv3sw source guard);
* coast masks close every face touching land, consistently across a cube seam
  (was: fv3edge edge masks);
* A-grid -> D-grid lift and D -> A reconstruction round-trip a smooth field
  (was: fv3edge cc<->edge lift);
* geostrophic adjustment runs stably and keeps eta near-zonal (was: fv3edge
  end-to-end);

plus the conservation contract the port is built on: wet volume, heat and salt
are conserved to round-off with motion and coastlines, land cells never change,
and a state at rest stays at rest.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.core.precision import (  # noqa: E402
    PrecisionPolicy, get_policy, set_policy,
)
from legoesm.grids.cubed_sphere import create_cubed_sphere  # noqa: E402
from legoesm.ocean.dynamics.barotropic_duo import (  # noqa: E402
    DuoBarotropicCore, barotropic_substeps_fv3duo,
)
from legoesm.ocean.dynamics.ocean_model import OceanModel  # noqa: E402
from legoesm.ocean.init import rest_state_ocean  # noqa: E402
from legoesm.ocean.state import OceanConfig  # noqa: E402
from legoesm.ocean.vertical import (  # noqa: E402
    compute_layer_thickness, create_ocean_z_star,
)

N = 12
_CFG = OceanConfig(barotropic_staggering="fv3_duo", n_barotropic_substeps=30,
                   A_h=0.0, use_conservation_fixer=False)


@pytest.fixture(autouse=True, scope="module")
def _fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


@pytest.fixture(autouse=True)
def _release_compiled_steps():
    """Each test compiles its own duo step; kept together they exhaust LLVM
    section memory and abort the process."""
    yield
    jax.clear_caches()


@pytest.fixture(scope="module")
def setup(_fp64_policy):
    grid = create_cubed_sphere(N, gnomonic="ed", dtype=jnp.float64)
    z = create_ocean_z_star(8, H_max=4000.0)
    core = DuoBarotropicCore(grid, _CFG)
    return grid, z, core


def _nonzonal_fraction(eta, lat):
    """Variance of eta not explained by a smooth function of latitude
    (degree-10 polynomial in sin(lat), least squares over all cells)."""
    e = np.asarray(eta).ravel()
    s = np.sin(np.asarray(lat)).ravel()
    A = np.vander(s, 11)
    coef, *_ = np.linalg.lstsq(A, e, rcond=None)
    r = e - A @ coef
    return float(np.sum(r ** 2) / max(np.sum((e - e.mean()) ** 2), 1e-30))


def test_refuses_equiangular_grid_and_legacy_names():
    z = create_ocean_z_star(8, H_max=4000.0)
    with pytest.raises(ValueError, match="gnomonic_ed"):
        OceanModel(create_cubed_sphere(N), z, _CFG)
    g = create_cubed_sphere(N, gnomonic="ed")
    for legacy in ("fv3sw", "fv3edge"):
        with pytest.raises(ValueError, match="retired"):
            OceanModel(g, z, _CFG._replace(barotropic_staggering=legacy))


def test_builds_on_a_float32_grid():
    """Production precision: an ed grid stored in float32 still maps (its
    areas agree to its own rounding)."""
    core = DuoBarotropicCore(
        create_cubed_sphere(N, gnomonic="ed", dtype=jnp.float32), _CFG)
    assert core.map_max_area_rel < 1e-5


def test_cell_map_is_exact(setup):
    grid, _, core = setup
    assert core.map_max_area_rel < 1e-10
    # mapped legoESM centres sit on the duo's own A-grid centres
    ng = core.ng
    dlat = np.stack([np.asarray(gs["agrid_lat"])[ng:ng + N, ng:ng + N]
                     for gs in core.ctx.gs6])
    mlat = np.asarray(core.lego_to_duo(jnp.asarray(grid.lat)))
    assert np.max(np.abs(mlat - dlat)) < 0.05 * (0.5 * np.pi / N)
    f = jnp.asarray(np.random.default_rng(0).normal(size=(6, N, N)))
    assert bool(jnp.all(core.duo_to_lego(core.lego_to_duo(f)) == f))


def test_coast_masks_close_land_faces_across_a_seam(setup):
    """One land cell on a face edge: its four C faces are closed on its own
    face AND the seam face seen from the neighbouring tile is closed too."""
    grid, _, core = setup
    wet = np.ones((6, N, N))
    wet[0, 0, N // 2] = 0.0          # legoESM face 0, on its i=0 edge
    wet6 = np.asarray(core.lego_to_duo(jnp.asarray(wet)))
    t, i, j = (int(a[0]) for a in np.nonzero(wet6 == 0.0))
    bnd = core.boundary(jnp.asarray(wet6), jnp.zeros((6, N, N)))
    ng = core.ng
    cx, cy = np.asarray(bnd.cmask_x), np.asarray(bnd.cmask_y)
    I, J = i + ng, j + ng
    assert cx[t, I, J] == 0.0 and cx[t, I + 1, J] == 0.0
    assert cy[t, I, J] == 0.0 and cy[t, I, J + 1] == 0.0
    # exactly 4 compute-window faces closed on the land cell's tile
    win_x = cx[t, ng:ng + N + 1, ng:ng + N]
    win_y = cy[t, ng:ng + N, ng:ng + N + 1]
    assert int((win_x == 0).sum() + (win_y == 0).sum()) == 4
    # the seam face is closed on the neighbouring tile as well: one compute
    # window there has exactly one closed boundary face
    closed_elsewhere = 0
    for tt in range(6):
        if tt == t:
            continue
        closed_elsewhere += int(
            (cx[tt, ng:ng + N + 1, ng:ng + N] == 0).sum()
            + (cy[tt, ng:ng + N, ng:ng + N + 1] == 0).sum())
    assert closed_elsewhere == 1


def test_lift_and_reconstruction_round_trip(setup):
    """Geographic A winds -> D (FV3 update_dwinds_phys) -> A (FV3 c2l_ord4)
    recovers a smooth solid-body field to < 1 %."""
    grid, _, core = setup
    lat = core.lego_to_duo(jnp.asarray(grid.lat))
    ue = 30.0 * jnp.cos(lat)
    vn = jnp.zeros_like(ue)
    u, v = core.lift(ue, vn)
    ue2, vn2 = core.to_geo(u, v)
    rel = float(jnp.sqrt(jnp.mean((ue2 - ue) ** 2) / jnp.mean(ue ** 2)))
    assert rel < 0.01
    assert float(jnp.sqrt(jnp.mean(vn2 ** 2))) < 0.01 * 30.0
    # the replace coupling applies this round trip once per ocean step:
    # its kinetic-energy loss on a wavenumber-4 field stays below the
    # retired legacy core's own round trip (C24: duo 0.6 %, legacy 2.3 %)
    if N == 12:
        lon = core.lego_to_duo(jnp.asarray(grid.lon))
        ue = 20.0 * jnp.cos(lat) * jnp.sin(lat) * jnp.cos(4.0 * lon)
        vn = 20.0 * jnp.cos(lat) * jnp.sin(2.0 * lon)
        ue2, vn2 = core.to_geo(*core.lift(ue, vn))
        loss = 1.0 - float(jnp.sum(ue2 ** 2 + vn2 ** 2)
                           / jnp.sum(ue ** 2 + vn ** 2))
        assert 0.0 <= loss < 0.083 / 2.0   # legacy C12: 8.3 %; duo: 2.4 %


def test_land_cells_untouched_by_the_acoustic_steps(setup):
    """Under moving coastal flow (a bump next to the lat=60 coast, which
    crosses cube seams) the WET duo mass is conserved to round-off: no water
    crosses a coast.  (Dry cells' depth is re-set every substep from the wet
    surface by refill_dry_surface, so it is not itself invariant.)  Fails
    without the contravariant-wind closure in d_sw1 (land gained
    ~1e-11/step)."""
    from legoesm.core.fv3_duo_stepper import (
        advance_duo_outer_step, full_acoustic_step_sixface)
    grid, _, core = setup
    g = _CFG.g
    lat, lon = np.asarray(grid.lat), np.asarray(grid.lon)
    wet = (np.abs(lat) < np.radians(60.0)).astype(np.float64)
    dl = np.angle(np.exp(1j * (lon - 1.0)))
    eta = 0.5 * np.exp(-((lat - 0.8) ** 2 + dl ** 2) / 0.05) * wet
    H = 4000.0
    bnd = core.boundary(core.lego_to_duo(jnp.asarray(wet)),
                        core.lego_to_duo(jnp.full((6, N, N), -g * H)))
    delp = core.pad(g * core.lego_to_duo(jnp.asarray(H + eta)))
    st = {"delp": delp, "pt": jnp.ones_like(delp),
          "u": jnp.zeros((6, core.m, core.m + 1)),
          "v": jnp.zeros((6, core.m + 1, core.m))}
    out = jax.jit(lambda s: advance_duo_outer_step(
        core.ctx, s, 1200.0, 20, d_ext=0.0, sw_cfg=core.sw_cfg,
        step_fn=full_acoustic_step_sixface, beta=core.beta, boundary=bnd,
        fori=True))(st)
    d0 = np.asarray(core.window(delp))
    d1 = np.asarray(core.window(out["delp"]))
    wet6 = np.asarray(core.lego_to_duo(jnp.asarray(wet))) > 0
    ng = core.ng
    area = np.stack([np.asarray(gs["area"])[ng:ng + N, ng:ng + N]
                     for gs in core.ctx.gs6])
    m0, m1 = np.sum((d0 * area)[wet6]), np.sum((d1 * area)[wet6])
    assert abs(m1 / m0 - 1.0) < 1e-14
    # the WET solution moved (dry depths are refilled by design)
    assert np.abs(d1[wet6] - d0[wet6]).max() > 1e-3 * g


def test_rest_stays_at_rest_with_coasts(setup):
    grid, z, core = setup
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    out = barotropic_substeps_fv3duo(st, 600.0, 30, grid, z, _CFG, core)
    assert float(jnp.max(jnp.abs(out.eta.data))) < 1e-12
    assert float(jnp.max(jnp.abs(out.u.data))) < 1e-12
    assert float(jnp.max(jnp.abs(out.v.data))) < 1e-12


@pytest.mark.parametrize("fixer", [False, True])
def test_volume_heat_salt_conserved_with_motion_and_coasts(setup, monkeypatch,
                                                         fixer):
    """RULE 0 budget: a 0.5 m bump next to a coastline; after 5 ocean steps
    the wet volume, heat and salt content change by round-off only and land
    cells are untouched.  Non-vacuous: without the coast closure in
    ``d_sw1`` (the contravariant-wind mask) the land cells gain ~1e-11 of
    their mass per step and this test fails (measured when introduced).
    Heat changes by exactly the heating the step declares (friction, the
    solver's two KE sinks, the water mixing lifts), also with the conservation
    fixer on (it must keep that heat, not remove it)."""
    grid, z, _ = setup
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    wet = np.asarray(st.land_mask.data)
    lat, lon = np.asarray(grid.lat), np.asarray(grid.lon)
    dl = np.angle(np.exp(1j * (lon - 1.0)))
    bump = 0.5 * np.exp(-((lat - 0.8) ** 2 + dl ** 2) / 0.05) * wet
    st = st._replace(eta=st.eta.replace(data=jnp.asarray(bump)))
    m = OceanModel(grid, z, _CFG._replace(use_conservation_fixer=fixer))
    A = np.asarray(grid.area) * wet

    def totals(s):
        eta, H = s.eta.data, s.H_bathy.data
        hk = np.asarray(compute_layer_thickness(
            eta, H, z, min_water_column_m=_CFG.min_water_column_m))
        return (float(np.sum(hk.sum(-1) * A)),
                float(np.sum(np.asarray(s.T.data) * hk * A[..., None])
                      + np.sum(np.asarray(s.heat_residual.data) * A)),
                float(np.sum(np.asarray(s.S.data) * hk * A[..., None])))

    # What the step hands to the heat budget, before it warms the water
    import legoesm.ocean.dynamics.barotropic_duo as bd
    import legoesm.ocean.dynamics.ocean_model as om
    handed = []
    flush = om.flush_heat_residual

    def recorded_flush(state, *args):
        out = flush(state, *args)
        jax.debug.callback(lambda *x: handed.append(tuple(map(float, x))), *(
            jnp.sum(q.heat_residual.data * jnp.asarray(A)) for q in (state, out)))
        return out
    monkeypatch.setattr(om, "flush_heat_residual", recorded_flush)
    # ... of which both KE sinks (RULE 0) are a part
    added = []
    for name in ("round_trip_ke_loss", "divergence_damping_ke_loss"):
        orig = getattr(bd, name)
        def recorded(*args, _orig=orig, **kwargs):
            loss = _orig(*args, **kwargs)
            jax.debug.callback(lambda x: added.append(float(x)),
                               jnp.sum(loss * jnp.asarray(A)))
            return loss
        monkeypatch.setattr(bd, name, recorded)

    t0 = totals(st)
    for _ in range(5):
        st = m.step(st, 600.0)
    t1 = totals(st)
    jax.effects_barrier()
    assert len(added) == 5 * (1 + _CFG.n_barotropic_substeps) and sum(added) > 0.0
    assert len(handed) == 5
    # into the water, plus what waits for the next step
    heat = sum(before - after for before, after in handed) + handed[-1][1]
    assert heat != 0.0
    for a, b, d in zip(t0, t1, (0.0, heat, 0.0)):
        assert abs(b - a - d) / abs(a) < 1e-13
    assert float(jnp.max(jnp.abs(st.eta.data * (1.0 - wet)))) == 0.0
    assert float(jnp.max(jnp.abs(st.u.data))) > 1e-3     # it did move


def _moving_cold_state(grid, z):
    """Coastal ocean at T = 0 (so the heat content IS the sink's heating,
    no cancellation) with a depth-uniform wavenumber-4 flow."""
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    wet = jnp.asarray(st.land_mask.data)
    lat, lon = jnp.asarray(grid.lat), jnp.asarray(grid.lon)
    nz = st.u.data.shape[-1]
    u = (20.0 * jnp.cos(lat) * jnp.sin(lat) * jnp.cos(4.0 * lon) * wet)
    v = 20.0 * jnp.cos(lat) * jnp.sin(2.0 * lon) * wet
    rep = lambda f: jnp.repeat(f[..., None], nz, axis=-1)  # noqa: E731
    return st._replace(u=st.u.replace(data=rep(u)),
                       v=st.v.replace(data=rep(v)),
                       T=st.T.replace(data=jnp.zeros_like(st.T.data)))


def _ke_heat(s, grid, z):
    """Kinetic and heat energy per unit rho_0 [m^5/s^2]; the heat counts
    the not-yet-registered ``heat_residual``."""
    f64 = jnp.float64
    hk = compute_layer_thickness(
        jnp.asarray(s.eta.data, f64), jnp.asarray(s.H_bathy.data, f64), z,
        min_water_column_m=_CFG.min_water_column_m)
    A = jnp.asarray(grid.area, f64)
    from legoesm.ocean.eos import c_sw
    u = jnp.asarray(s.u.data, f64)
    v = jnp.asarray(s.v.data, f64)
    ke = 0.5 * jnp.sum(A[..., None] * hk * (u ** 2 + v ** 2))
    heat = c_sw * (jnp.sum(A[..., None] * hk * jnp.asarray(s.T.data, f64))
                   + jnp.sum(A * jnp.asarray(s.heat_residual.data, f64)))
    return float(ke), float(heat)


@pytest.mark.parametrize("angle_scale", [1.0, 1.001])
def test_round_trip_ke_loss_becomes_heat(setup, angle_scale):
    """RULE 0 budget of the A->D->A round trip, isolated with dt = 0 (the
    acoustic substeps are inert, the lift/mask/c2l round trip still runs):
    KE_in - KE_out - sink = 0 and the heat gained IS the sink, to round-off
    (x64).  Fails with the sink removed: the round trip loses ~0.1-1 % of
    the KE (6.1 % at C12 with coasts) and the heat would stay 0.  The duo's del-6 divergence damping
    is switched off here: FV3 applies it per substep with no dt factor, so
    it is not inert at dt = 0 and is not part of the round trip.
    ``angle_scale`` != 1 makes the grid angle non-orthonormal: the sink
    must still equal the 3-D KE change (a geographic-speed loss does not)."""
    grid, z, _ = setup
    grid = grid._replace(cos_angle=angle_scale * grid.cos_angle,
                         sin_angle=angle_scale * grid.sin_angle)
    cfg = _CFG._replace(barotropic_duo_d4_bg=0.0)
    core = DuoBarotropicCore(grid, cfg)
    st = _moving_cold_state(grid, z)
    out = barotropic_substeps_fv3duo(st, 0.0, 30, grid, z, cfg, core)
    ke0, h0 = _ke_heat(st, grid, z)
    ke1, h1 = _ke_heat(out, grid, z)
    assert h0 == 0.0
    loss = ke0 - ke1
    assert loss > 1e-3 * ke0      # the round trip did lose (6.1 % here: C12, coasts)
    assert abs(ke0 - ke1 - h1) < 1e-10 * loss       # ... and it became heat
    assert float(jnp.max(jnp.abs(out.eta.data - st.eta.data))) < 1e-12


def test_round_trip_sink_heat_with_moving_dynamics(setup):
    """With dt > 0 the heat the step adds equals the round-trip loss it
    measures, rho_0 c_sw sum_k h_k(eta_new) dT = sum h_col/2 d|A|^2."""
    from legoesm.ocean.dynamics.barotropic_duo import (
        _depth_mean, round_trip_ke_loss)
    grid, z, _ = setup
    cfg = _CFG._replace(barotropic_duo_d4_bg=0.0)
    core = DuoBarotropicCore(grid, cfg)
    st = _moving_cold_state(grid, z)
    out = barotropic_substeps_fv3duo(st, 600.0, 30, grid, z, cfg, core)
    U, V, ue, vn, ca, sa, wet = _depth_mean(st, grid, z, _CFG, core)
    u0, v0 = core.lift(ue, vn)
    bnd = core.boundary(core.lego_to_duo(wet), core.lego_to_duo(
        -_CFG.g * jnp.asarray(st.H_bathy.data)))
    hk = compute_layer_thickness(st.eta.data, st.H_bathy.data, z,
                                 min_water_column_m=_CFG.min_water_column_m)
    loss = round_trip_ke_loss(core, jnp.sum(hk, -1), U, V, ue, vn,
                              u0 * bnd.dmask_u, v0 * bnd.dmask_v, ca, sa,
                              wet)
    expect = float(jnp.sum(jnp.asarray(grid.area) * loss))
    _, h1 = _ke_heat(out, grid, z)
    assert expect > 0.0
    assert abs(h1 - expect) < 1e-10 * expect


@pytest.mark.parametrize("damping", [0.0, 0.12])
def test_fp32_storage_keeps_sub_ulp_frictional_heat(setup, damping):
    """Owner ruling 2026-12-05: the round trip's heating per step (~1e-7 K
    here, at 0.08 m/s) is below half an fp32 ulp of T = 15 degC, so a plain
    fp32 store would round it away every step.  ``heat_residual`` carries
    it until it registers: over 40 round trips stored in fp32 the
    cumulative heat (T content + residual) matches an x64 run to the fp32
    rounding of the winds, and some of it has entered T. Both the pure
    round trip and the production divergence-damping path are exercised.  Fails if the
    flush drops the residual (the fp32 heat stays 0)."""
    from legoesm.ocean.frictional_heat import flush_heat_residual
    grid, z, _ = setup
    cfg = _CFG._replace(barotropic_duo_d4_bg=damping)
    core = DuoBarotropicCore(grid, cfg)
    st0 = _moving_cold_state(grid, z)
    st0 = st0._replace(
        u=st0.u.replace(data=0.004 * st0.u.data),
        v=st0.v.replace(data=0.004 * st0.v.data),
        T=st0.T.replace(data=jnp.full_like(st0.T.data, 15.0)))
    f32 = jnp.float32

    def store32(s):
        return jax.tree.map(
            lambda x: x.astype(f32) if (isinstance(x, jax.Array) and
                                        x.dtype == jnp.float64) else x, s)

    step = jax.jit(lambda s: barotropic_substeps_fv3duo(
        s, 0.0, 30, grid, z, cfg, core))
    runs = {}
    for name, dtype in (("x64", jnp.float64), ("fp32", f32)):
        st = store32(st0) if dtype == f32 else st0
        _, h0 = _ke_heat(st, grid, z)
        per_step = []
        for _ in range(40):
            s1 = step(st)
            per_step.append(float(jnp.max(jnp.abs(
                s1.heat_residual.data - st.heat_residual.data))))
            st = flush_heat_residual(s1, z, cfg, dtype)
            if dtype == f32:
                st = store32(st)
        _, h1 = _ke_heat(st, grid, z)
        runs[name] = (h1 - h0, st, max(per_step))
    gain64, ref64, _ = runs["x64"]
    gain32, st32, q_step = runs["fp32"]
    ke0, _ = _ke_heat(st0, grid, z)
    ke64, _ = _ke_heat(ref64, grid, z)
    assert abs(ke0 - ke64 - gain64) < 1e-4 * (ke0 - ke64)
    col_min = float(jnp.min(jnp.where(st0.land_mask.data > 0,
                                      st0.H_bathy.data, jnp.inf)))
    assert q_step / col_min < 0.5 * float(jnp.finfo(f32).eps) * 15.0 / 2
    assert gain64 > 0.0
    assert abs(gain32 - gain64) < 1e-4 * gain64
    assert float(jnp.max(jnp.abs(st32.T.data - 15.0))) > 0.0   # registered


@pytest.mark.parametrize("fixer", [False, True])
def test_model_step_flushes_heat_residual_into_fp32_storage(setup, fixer):
    """Production path under the mixed policy (fp32 storage, fp64
    accumulation): OceanModel.step moves a seeded heat_residual into T
    (stored fp32) without losing it.  The seeded run is compared with an
    unseeded one, so only the flush is measured.  With the fixer on, the
    unseeded step itself must also hold heat to two cell quanta (the fixer
    used to move it by ~1e12 K m^3 per step under fp32 storage).  Fails if
    the step stops flushing (the residual stays) or the flush drops what
    T cannot resolve (the budget breaks)."""
    from legoesm.ocean.budgets import compute_tracer_budget
    grid, z, _ = setup
    A = np.asarray(grid.area, np.float64)

    def heat(s):
        T = np.asarray(s.T.data, np.float64) + (
            0.0 if s.T_lo is None else np.asarray(s.T_lo.data, np.float64))
        hk = np.asarray(compute_layer_thickness(
            jnp.asarray(s.eta.data, jnp.float64),
            jnp.asarray(s.H_bathy.data, jnp.float64), z,
            min_water_column_m=_CFG.min_water_column_m))
        return (float(np.sum(A[..., None] * hk * T))
                + float(np.sum(A * np.asarray(s.heat_residual.data,
                                              np.float64))))

    old = get_policy()
    set_policy(PrecisionPolicy.mixed())
    try:
        f32 = jnp.float32
        st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
        st = jax.tree.map(lambda x: x.astype(f32) if (
            isinstance(x, jax.Array) and x.dtype == jnp.float64) else x, st)
        m = OceanModel(grid, z, _CFG._replace(use_conservation_fixer=fixer))
        runs = {}
        for q in (0.0, 2.0):
            s0 = st._replace(heat_residual=st.heat_residual.replace(
                data=(q * st.land_mask.data).astype(f32)))
            s1 = m.step(s0, 600.0)
            runs[q] = (s0, s1)
    finally:
        set_policy(old)
    s0, s1 = runs[2.0]
    q_in = float(np.sum(A * np.asarray(s0.heat_residual.data, np.float64)))
    q_out = float(np.sum(A * np.abs(np.asarray(s1.heat_residual.data,
                                                np.float64))))
    assert s1.T.data.dtype == f32
    assert q_out < 0.01 * q_in                      # flushed into T
    d_seeded = heat(s1) - heat(s0)
    d_plain = heat(runs[0.0][1]) - heat(runs[0.0][0])
    assert abs(d_seeded - d_plain) < 1e-6 * q_in    # the flush loses nothing
    if fixer:
        T = np.asarray(runs[0.0][1].T.data)
        hk = np.asarray(compute_layer_thickness(
            jnp.asarray(s1.eta.data, jnp.float64),
            jnp.asarray(s1.H_bathy.data, jnp.float64), z,
            min_water_column_m=_CFG.min_water_column_m))
        quantum = np.max(A[..., None] * hk * np.spacing(np.abs(T)).astype(np.float64))
        assert abs(d_plain) <= 2.0 * quantum, (d_plain, quantum)
    # the shared tracer-budget diagnostic counts the residual too
    b0, b1 = (compute_tracer_budget(x, z, grid_type="cubed_sphere",
                                    grid=grid).heat_content
              for x in (s0, s1))
    p0, p1 = (compute_tracer_budget(x, z, grid_type="cubed_sphere",
                                    grid=grid).heat_content
              for x in runs[0.0])
    assert abs((b1 - b0) - (p1 - p0)) < 1e-5 * (b0 - p0)


def test_integrate_scan_accepts_a_state_without_heat_residual(setup):
    """A state built with the original seven fields (heat_residual None)
    still integrates under lax.scan: the carry is seeded with zeros."""
    grid, z, _ = setup
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    st = st._replace(heat_residual=None)
    m = OceanModel(grid, z, _CFG)
    final, _ = m.integrate_scan(st, 2, 600.0)
    assert final.heat_residual is not None
    assert float(jnp.max(jnp.abs(final.heat_residual.data))) < 1e-12


@pytest.mark.parametrize("angle_scale", [1.0, 1.001])
def test_divergence_damping_ke_loss_becomes_heat(setup, angle_scale):
    """The former 0.84 % unrouted KE now becomes column heat. At dt=0
    substeps contain only damping, so KE + heat close to round-off,
    including a non-orthonormal grid angle. The damping-off arm proves
    that the routed increment belongs to damping, not the round trip."""
    grid, z, _ = setup
    grid = grid._replace(cos_angle=angle_scale * grid.cos_angle,
                         sin_angle=angle_scale * grid.sin_angle)
    core = DuoBarotropicCore(grid, _CFG)
    st = _moving_cold_state(grid, z)
    out = barotropic_substeps_fv3duo(st, 0.0, 30, grid, z, _CFG, core)
    ke0, _ = _ke_heat(st, grid, z)
    ke1, h1 = _ke_heat(out, grid, z)
    assert abs(ke0 - ke1 - h1) < 1e-12 * ke0
    cfg_off = _CFG._replace(barotropic_duo_d4_bg=0.0)
    off = barotropic_substeps_fv3duo(
        st, 0.0, 30, grid, z, cfg_off, DuoBarotropicCore(grid, cfg_off))
    ke_off, h_off = _ke_heat(off, grid, z)
    assert abs(ke0 - ke_off - h_off) < 1e-12 * ke0
    assert h1 - h_off > 1e-3 * ke0
    assert abs(h1 - h_off - (ke_off - ke1)) < 1e-10 * (h1 - h_off)
    print(f"BUDGET angle={angle_scale} initial_ke={ke0:.17g} "
          f"damping_ke_loss={ke_off-ke1:.17g} damping_heat={h1-h_off:.17g} "
          f"closure_fraction={(ke0-ke1-h1)/ke0:.17g}")


@pytest.mark.parametrize("dt", [0.0, 60.0])
def test_one_substep_damping_heat_closes_with_shear_and_coasts(small, dt):
    """Paired full ocean calls from identical states differ only in
    damping. For ONE substep it changes winds after mass transport, so
    eta, mass, salt and PE agree, and the KE difference is exactly heat.
    Uses non-orthonormal angles, coastal masks and vertical shear."""
    grid, z, cfg, _ = small
    grid = grid._replace(cos_angle=1.001 * grid.cos_angle,
                         sin_angle=1.001 * grid.sin_angle)
    st = _moving_cold_state(grid, z)
    shear = jnp.linspace(-0.2, 0.3, st.u.data.shape[-1])
    st = st._replace(u=st.u.replace(data=st.u.data * (1.0 + shear)))
    on = barotropic_substeps_fv3duo(
        st, dt, 1, grid, z, cfg, DuoBarotropicCore(grid, cfg))
    cfg_off = cfg._replace(barotropic_duo_d4_bg=0.0)
    off = barotropic_substeps_fv3duo(
        st, dt, 1, grid, z, cfg_off, DuoBarotropicCore(grid, cfg_off))
    np.testing.assert_array_equal(on.eta.data, off.eta.data)
    np.testing.assert_array_equal(on.S.data, off.S.data)
    k_on, h_on = _ke_heat(on, grid, z)
    k_off, h_off = _ke_heat(off, grid, z)
    loss = k_off - k_on
    from legoesm.ocean.eos import c_sw
    h = compute_layer_thickness(on.eta.data, on.H_bathy.data, z,
                                 min_water_column_m=cfg.min_water_column_m)
    column_loss = 0.5 * jnp.sum(h * (
        (off.u.data - on.u.data) * (off.u.data + on.u.data)
        + (off.v.data - on.v.data) * (off.v.data + on.v.data)), axis=-1)
    column_heat = c_sw * (on.heat_residual.data - off.heat_residual.data)
    np.testing.assert_allclose(column_heat, column_loss, rtol=0.0,
                               atol=1e-10 * float(jnp.max(jnp.abs(column_loss))))
    assert loss > 1e-5 * k_off
    assert abs(loss - (h_on - h_off)) < 1e-10 * loss
    print(f"PAIRED dt={dt} damping_ke_loss={loss:.17g} "
          f"damping_heat={h_on-h_off:.17g} "
          f"closure_fraction={(loss-h_on+h_off)/loss:.17g}")


def test_damping_heat_gradient_matches_finite_difference(small):
    """The accumulated heat participates in reverse mode through the
    actual damping and c2l, not just through the round-trip sink."""
    grid, z, cfg, core = small
    st = _moving_cold_state(grid, z)
    area = jnp.asarray(grid.area)
    cfg_off = cfg._replace(barotropic_duo_d4_bg=0.0)
    core_off = DuoBarotropicCore(grid, cfg_off)
    def loss(scale):
        s = st._replace(u=st.u.replace(data=scale * st.u.data),
                        v=st.v.replace(data=scale * st.v.data))
        out = barotropic_substeps_fv3duo(s, 60.0, 2, grid, z, cfg, core)
        off = barotropic_substeps_fv3duo(s, 60.0, 2, grid, z, cfg_off, core_off)
        return jnp.sum(area * (out.heat_residual.data
                               - off.heat_residual.data)) / jnp.sum(area)
    value_grad = jax.jit(jax.value_and_grad(loss))
    val, ad = value_grad(1.0)
    eps = 1e-5
    fd = (value_grad(1.0 + eps)[0] - value_grad(1.0 - eps)[0]) / (2 * eps)
    assert float(val) > 0.0 and float(ad) > 0.0
    assert abs(float(ad - fd)) < 1e-5 * abs(float(fd))


def _two_arms(grid, z, cfg, core, st, monkeypatch, fn):
    """``fn()`` with the ocean's batched duo step, then with the literal
    six-face loop (``batched=False``)."""
    import legoesm.core.fv3_duo_stepper as fds
    orig = fds.full_acoustic_step_sixface
    batched = fn()
    monkeypatch.setattr(fds, "full_acoustic_step_sixface",
                        lambda *a, **k: orig(*a, **{**k, "batched": False}))
    loop = fn()
    monkeypatch.setattr(fds, "full_acoustic_step_sixface", orig)
    return batched, loop


@pytest.fixture(scope="module")
def small(_fp64_policy):
    grid = create_cubed_sphere(8, gnomonic="ed", dtype=jnp.float64)
    z = create_ocean_z_star(4, H_max=4000.0)
    cfg = _CFG._replace(n_barotropic_substeps=2)
    return grid, z, cfg, DuoBarotropicCore(grid, cfg)


def test_batched_faces_match_the_face_loop(small, monkeypatch):
    """The ocean's vmap-over-faces duo step equals the literal face loop:
    state after two substeps and the gradient through them, fp64.
    Measured max relative difference 5.3e-16 (gradient); 1e-12 bound."""
    grid, z, cfg, core = small
    st = _moving_cold_state(grid, z)

    def loss(u):
        o = barotropic_substeps_fv3duo(st._replace(u=st.u.replace(data=u)),
                                       600.0, 2, grid, z, cfg, core)
        return jnp.sum(o.eta.data ** 2) + jnp.sum(o.u.data ** 2)

    def fn():
        out = barotropic_substeps_fv3duo(st, 600.0, 2, grid, z, cfg, core)
        return out, jax.grad(loss)(st.u.data)
    (ob, gb), (ol, gl) = _two_arms(grid, z, cfg, core, st, monkeypatch, fn)
    for a, b in ((ob.eta.data, ol.eta.data), (ob.u.data, ol.u.data),
                 (ob.v.data, ol.v.data),
                 (ob.heat_residual.data, ol.heat_residual.data), (gb, gl)):
        scale = float(jnp.max(jnp.abs(b)))
        assert float(jnp.max(jnp.abs(a - b))) <= 1e-12 * scale


def test_gradient_program_is_face_batched(small, monkeypatch):
    """The compiled gradient of the ocean barotropic carries one copy of
    each FV3 kernel, not six: its lowered program has under 40 % of the
    face loop's operations (measured 26 %).  Six copies exhausted the
    process's memory mappings after four cube-ocean gradient compiles
    (56,659 of 65,530), which aborted the ocean AD suite."""
    grid, z, cfg, core = small
    st = _moving_cold_state(grid, z)

    def loss(u):
        o = barotropic_substeps_fv3duo(st._replace(u=st.u.replace(data=u)),
                                       600.0, 2, grid, z, cfg, core)
        return jnp.sum(o.u.data ** 2)

    def fn():
        txt = jax.jit(jax.grad(loss)).lower(st.u.data).as_text()
        return sum(1 for ln in txt.splitlines() if "stablehlo." in ln)
    n_batched, n_loop = _two_arms(grid, z, cfg, core, st, monkeypatch, fn)
    assert n_batched < 0.4 * n_loop, (n_batched, n_loop)


def test_zonal_free_surface_stays_zonal(setup):
    """A zonally-symmetric free surface (no land) advanced by the duo
    barotropic keeps its zonal symmetry (the A-grid solver grew a 40 %
    non-zonal imprint)."""
    grid, z, core = setup
    st = rest_state_ocean(grid, z, land_lat_threshold=90.0)
    lat = np.asarray(grid.lat)
    eta0 = 0.1 * np.exp(-((np.degrees(lat) - 30.0) / 20.0) ** 2)
    st = st._replace(eta=st.eta.replace(data=jnp.asarray(eta0)))
    f = jax.jit(lambda s: barotropic_substeps_fv3duo(
        s, 600.0, 30, grid, z, _CFG, core))
    for _ in range(10):     # 10 * 600 s = 1.7 h of barotropic substeps
        st = f(st)
    eta = np.asarray(st.eta.data)
    assert np.all(np.isfinite(eta))
    assert np.abs(eta).max() > 1e-3
    assert _nonzonal_fraction(eta, lat) < 0.05


def test_matrix_cube_ocean_uses_duo_never_a_grid():
    """Source guard on the shared cube matrix config block (the symbol that
    builds the cube OceanConfig for both matrix drivers)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                           / "scripts" / "matrix"))
    from ocean_test_matrix.setup import cube_matrix_ocean_config_kwargs
    kw = cube_matrix_ocean_config_kwargs(physics=None)
    assert kw["barotropic_staggering"] == "fv3_duo"


def test_geostrophic_adjustment_stable_and_zonal():
    """End-to-end through the matrix setup: the zonal-thermal-wind geostrophic
    case steps stably for 0.5 day and eta stays zonal away from the polar
    coast (|lat| < 60).  The jagged cell-wise lat>80 polar coast forces a
    genuinely non-zonal response there, so the whole-sphere fraction is not
    a zonality measure (measured 0.25 at 0.5 day vs 0.027 within 60 deg;
    the legacy over-damped core barely moved eta: max 0.11 m vs 0.34 m on
    the lat-lon reference and 0.36 m here)."""
    import importlib.util
    import sys
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "scripts" / "matrix"))
    spec = importlib.util.spec_from_file_location(
        "rom_duo_t", root / "scripts" / "matrix" / "run_ocean_test_matrix.py")
    rom = importlib.util.module_from_spec(spec)
    sys.modules["rom_duo_t"] = rom
    spec.loader.exec_module(rom)
    tc = rom.TestCase(case="geostrophic_adjustment", grid_type="cubed_sphere",
                      resolution="C24", duration_days=10.0, quick_days=1.0)
    grid, z, config, m, _, _, _ = rom._create_ocean_setup(tc)
    assert config.barotropic_staggering == "fv3_duo"
    st = rom._create_rest_state(tc, grid, z)
    st = rom._add_baroclinic_perturbation(st, "cubed_sphere", grid, z)
    for _ in range(int(0.5 * 86400 / 300.0)):
        st = m.step(st, 300.0)
    eta = np.asarray(st.eta.data)
    assert np.all(np.isfinite(eta)), "fv3_duo barotropic unstable"
    # amplitude window: the lat-lon 36x72 reference peaks at 0.34 m (4.7 h)
    # and is 0.18 m at 11 h; this core gives 0.36 m at 12 h; the retired
    # over-damped legacy core gave 0.115 m and a dead core gives 0
    assert 0.15 < np.abs(eta).max() < 1.0
    lat = np.asarray(grid.lat)
    mid = np.abs(lat) < np.radians(60.0)
    assert _nonzonal_fraction(eta[mid], lat[mid]) < 0.05


def test_wind_driven_gyre_has_no_seam_mass_pileup(tmp_path):
    """stommel_gyre_tracer (C24, wind-driven basin crossing a cube seam),
    1 day through the matrix: max|eta| stays at the lat-lon level.  The
    refuted INCREMENT coupling (U + c2l(D1) - c2l(D0)) re-lifted the part of
    U the D lift turns into divergence every step and piled water up at a
    seam cell: 0.045 m at day 0.9 and growing linearly (0.46 m at day 5);
    the replace coupling gives 0.014 m (lat-lon 36x72: 0.026 m at day 5)."""
    import csv
    import sys
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "scripts" / "matrix"))
    from ocean_test_matrix import main
    argv = sys.argv
    sys.argv = ["m", "--only", "=stommel_gyre_tracer", "--grid",
                "cubed_sphere", "--days", "1", "--output", str(tmp_path)]
    try:
        main()
    finally:
        sys.argv = argv
    f = tmp_path / "stommel_gyre_tracer" / "cubed_sphere" / "C24" / \
        "mean_timeseries.csv"
    rows = list(csv.DictReader(open(f)))
    eta = [float(r["max_abs_eta"]) for r in rows]
    assert float(rows[-1]["time_days"]) == pytest.approx(1.0, abs=0.01)
    assert all(np.isfinite(eta))
    assert max(eta) < 0.03, max(eta)
    assert max(eta) > 0.005, max(eta)       # a forced response exists


def test_open_face_fluxes_never_read_dry_cells(setup):
    """d_sw1 with the wet-only hord-8 reconstruction: for FIXED C winds, the
    delp and pt fluxes through every face are bit-unchanged when only the
    DRY cells' depth is changed (a dry block on a face edge, so the seam is
    exercised).  Non-vacuous: the certified kernel (wet=None) does see the
    dry value at open faces within two cells of the coast."""
    from legoesm.core.fv3_duo_sw_core import d_sw1_duo
    grid, _, core = setup
    g = _CFG.g
    ctx = core.ctx
    lat, lon = np.asarray(grid.lat), np.asarray(grid.lon)
    wet = np.ones((6, N, N))
    wet[(np.abs(lat - 0.2) < 0.25) & (np.abs(np.angle(
        np.exp(1j * (lon - 0.79)))) < 0.25)] = 0.0     # straddles a seam
    assert 0 < (wet == 0).sum() < 6 * N * N // 4
    bnd = core.boundary(core.lego_to_duo(jnp.asarray(wet)),
                        jnp.zeros((6, N, N)))
    m, ng, npx = core.m, core.ng, ctx.npx
    I = jnp.arange(m)[:, None]
    J = jnp.arange(m)[None, :]
    uc = 20.0 * jnp.sin(0.7 * jnp.arange(m + 1))[:, None] * jnp.ones((1, m))
    vc = 15.0 * jnp.cos(0.5 * jnp.arange(m + 1))[None, :] * jnp.ones((m, 1))
    eta = 0.3 * jnp.sin(0.9 * I) * jnp.cos(0.6 * J)
    dry = np.asarray(bnd.wet6) < 0.5
    zx, zy = jnp.zeros((npx, N)), jnp.zeros((N, npx))
    zcx, zcy = jnp.zeros((npx, m)), jnp.zeros((m, npx))

    ptw = 1.0 + 0.2 * jnp.cos(0.8 * I + 0.3 * J)

    def fluxes(h_dry, use_wet, pt_dry=1.0):
        out = []
        for t in range(6):
            delp = g * jnp.where(dry[t], h_dry, 4000.0 + eta)
            pt = jnp.where(dry[t], pt_dry, ptw)
            r = d_sw1_duo(delp, pt, jnp.zeros((m, m)),
                          uc * bnd.cmask_x[t], vc * bnd.cmask_y[t],
                          zx, zy, zcx, zcy, ctx.gs6[t], ctx.flags6[t],
                          ctx.bd, npx, npx, dt=10.0, hord_tr=8, hord_vt=8,
                          hord_tm=8, hord_dp=8, nord_v=2, damp_v=0.0,
                          nq=int(ctx.tab.nq), workspace_sentinel=0.0,
                          coast_mask=(bnd.cmask_x[t], bnd.cmask_y[t]),
                          wet=bnd.wet6[t] if use_wet else None)
            out.append((np.asarray(r["allflux_x"])[..., (0, 3)],
                        np.asarray(r["allflux_y"])[..., (0, 3)]))
        return out

    a = fluxes(4000.0, True)
    for b in (fluxes(1500.0, True), fluxes(4000.0, True, pt_dry=7.0)):
        for (ax, ay), (bx, by) in zip(a, b):
            assert np.array_equal(ax, bx) and np.array_equal(ay, by)
    # non-vacuous, per field (slot 0 delp, slot 1 pt) and per sweep axis
    a0 = fluxes(4000.0, False)
    for b0, k in ((fluxes(1500.0, False), 0), (fluxes(4000.0, False, 7.0), 1)):
        assert any(not np.array_equal(x[0][..., k], y[0][..., k])
                   for x, y in zip(a0, b0))
        assert any(not np.array_equal(x[1][..., k], y[1][..., k])
                   for x, y in zip(a0, b0))


def test_wet_solution_never_reads_dry_bathymetry(setup):
    """Full barotropic call (c_sw, PG-C, d_sw transport, D-grid PGF, all
    substeps) with a coastal free-surface slope and moving water: the wet
    eta and velocity are bit-identical when only the DRY cells' bathymetry
    changes -- the dry cells near a coast take the wet side's depth and
    surface (zero-gradient fills), so neither the PPM transport nor the
    corner pressure-gradient stencils see the dry value."""
    grid, z, core = setup
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    wet = np.asarray(st.land_mask.data)
    lat, lon = np.asarray(grid.lat), np.asarray(grid.lon)
    eta = 0.4 * np.exp(-((lat - 0.9) ** 2 + np.angle(
        np.exp(1j * (lon - 1.0))) ** 2) / 0.05) * wet
    st = st._replace(eta=st.eta.replace(data=jnp.asarray(eta)))
    f = jax.jit(lambda s: barotropic_substeps_fv3duo(
        s, 600.0, 30, grid, z, _CFG, core))
    a = f(f(st))
    H2 = jnp.where(wet > 0.5, st.H_bathy.data, 777.0)
    b = f(f(st._replace(H_bathy=st.H_bathy.replace(data=H2))))
    for x, y in ((a.eta.data, b.eta.data), (a.u.data, b.u.data),
                 (a.v.data, b.v.data)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert float(jnp.max(jnp.abs(a.u.data))) > 1e-4


def test_dry_surface_refill_tracks_the_wet_surface(setup):
    """refill_dry_surface (run before every acoustic substep): a dry cell
    next to the coast takes the mean surface gz = hs + delp of its wet
    neighbours (current values, not the ones from the start of the ocean
    step), wet cells are bit-unchanged, and an all-wet mask is a no-op."""
    from legoesm.core.fv3_duo_stepper import refill_dry_surface
    grid, _, core = setup
    g = _CFG.g
    lat = np.asarray(grid.lat)
    wet = (np.abs(lat) < np.radians(60.0)).astype(np.float64)
    hs_c = core.lego_to_duo(jnp.full((6, N, N), -g * 4000.0))
    bnd = core.boundary(core.lego_to_duo(jnp.asarray(wet)), hs_c)
    m = core.m
    I = jnp.arange(m)[:, None]
    J = jnp.arange(m)[None, :]
    surf = 0.3 * jnp.sin(0.9 * I) * jnp.cos(0.6 * J)
    delp = jnp.broadcast_to(g * (4000.0 + surf), (6, m, m))
    out = refill_dry_surface(delp, bnd, core.tab)
    w = np.asarray(bnd.wet6) > 0.5
    assert np.array_equal(np.asarray(out)[w], np.asarray(delp)[w])
    gz = np.asarray(bnd.hs6 + out)
    gz_in = np.asarray(bnd.hs6 + delp)
    ng = core.ng
    checked = 0
    for t in range(6):
        for i in range(ng, ng + N):
            for j in range(ng, ng + N):
                if w[t, i, j]:
                    continue
                nb = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
                vals = [gz_in[t, a, b] for a, b in nb if w[t, a, b]]
                if vals:
                    assert abs(gz[t, i, j] - np.mean(vals)) <= 1e-9 * g
                    checked += 1
    assert checked > 0
    allwet = bnd._replace(wet6=jnp.ones_like(bnd.wet6))
    assert np.array_equal(np.asarray(refill_dry_surface(delp, allwet,
                                                        core.tab)),
                          np.asarray(delp))
