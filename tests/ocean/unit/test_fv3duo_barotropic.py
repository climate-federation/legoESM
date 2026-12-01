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
    DuoBarotropicCore, barotropic_substeps_fv3duo, seed_barotropic_dwinds,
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
    """Cellwise: under moving coastal flow (a bump next to the lat=60 coast,
    which crosses cube seams) every land cell's duo delp is bit-unchanged
    and the total duo mass is conserved to round-off.  Fails without the
    contravariant-wind closure in d_sw1 (land gained ~1e-11/step)."""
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
    land6 = np.asarray(core.lego_to_duo(jnp.asarray(1.0 - wet))) > 0
    assert np.array_equal(d1[land6], d0[land6])
    ng = core.ng
    area = np.stack([np.asarray(gs["area"])[ng:ng + N, ng:ng + N]
                     for gs in core.ctx.gs6])
    assert abs(np.sum(d1 * area) / np.sum(d0 * area) - 1.0) < 1e-14
    assert np.abs(d1 - d0).max() > 1e-3 * g      # the flow did move water


def test_rest_stays_at_rest_with_coasts(setup):
    grid, z, core = setup
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    out = barotropic_substeps_fv3duo(st, 600.0, 30, grid, z, _CFG, core)
    assert float(jnp.max(jnp.abs(out.eta.data))) < 1e-12
    assert float(jnp.max(jnp.abs(out.u.data))) < 1e-12
    assert float(jnp.max(jnp.abs(out.v.data))) < 1e-12


def test_volume_heat_salt_conserved_with_motion_and_coasts(setup):
    """RULE 0 budget: a 0.5 m bump next to a coastline; after 5 ocean steps
    the wet volume, heat and salt content change by round-off only and land
    cells are untouched.  Non-vacuous: without the coast closure in
    ``d_sw1`` (the contravariant-wind mask) the land cells gain ~1e-11 of
    their mass per step and this test fails (measured when introduced)."""
    grid, z, _ = setup
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    wet = np.asarray(st.land_mask.data)
    lat, lon = np.asarray(grid.lat), np.asarray(grid.lon)
    dl = np.angle(np.exp(1j * (lon - 1.0)))
    bump = 0.5 * np.exp(-((lat - 0.8) ** 2 + dl ** 2) / 0.05) * wet
    st = st._replace(eta=st.eta.replace(data=jnp.asarray(bump)))
    m = OceanModel(grid, z, _CFG)
    A = np.asarray(grid.area) * wet

    def totals(s):
        eta, H = s.eta.data, s.H_bathy.data
        hk = np.asarray(compute_layer_thickness(
            eta, H, z, min_water_column_m=_CFG.min_water_column_m))
        return (float(np.sum(hk.sum(-1) * A)),
                float(np.sum(np.asarray(s.T.data) * hk * A[..., None])),
                float(np.sum(np.asarray(s.S.data) * hk * A[..., None])))

    t0 = totals(st)
    for _ in range(5):
        st = m.step(st, 600.0)
    t1 = totals(st)
    for a, b in zip(t0, t1):
        assert abs(b - a) / abs(a) < 1e-13
    assert float(jnp.max(jnp.abs(st.eta.data * (1.0 - wet)))) == 0.0
    assert float(jnp.max(jnp.abs(st.u.data))) > 1e-3     # it did move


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

    def fluxes(h_dry, use_wet):
        out = []
        for t in range(6):
            delp = g * jnp.where(dry[t], h_dry, 4000.0 + eta)
            r = d_sw1_duo(delp, jnp.ones((m, m)), jnp.zeros((m, m)),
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

    a, b = fluxes(4000.0, True), fluxes(1500.0, True)
    for (ax, ay), (bx, by) in zip(a, b):
        assert np.array_equal(ax, bx) and np.array_equal(ay, by)
    a0, b0 = fluxes(4000.0, False), fluxes(1500.0, False)
    assert any(not np.array_equal(x[0], y[0]) for x, y in zip(a0, b0))


def _wn4_state(grid, z):
    """A smooth wavenumber-4 depth-mean flow (ocean grid-aligned basis), no
    land, flat free surface."""
    st = rest_state_ocean(grid, z, land_lat_threshold=90.0)
    lat, lon = np.asarray(grid.lat), np.asarray(grid.lon)
    ue = 0.5 * np.cos(lat) * np.sin(lat) * np.cos(4.0 * lon)
    vn = 0.5 * np.cos(lat) * np.sin(2.0 * lon)
    ca, sa = np.asarray(grid.cos_angle), np.asarray(grid.sin_angle)
    nz = st.u.data.shape[-1]
    u = np.repeat((ca * ue + sa * vn)[..., None], nz, -1)
    v = np.repeat((-sa * ue + ca * vn)[..., None], nz, -1)
    return st._replace(u=st.u.replace(data=jnp.asarray(u)),
                       v=st.v.replace(data=jnp.asarray(v)))


def _ke(st, grid):
    return float(jnp.sum((st.u.data[..., 0] ** 2 + st.v.data[..., 0] ** 2)
                         * grid.area))


def test_carried_dwinds_remove_the_per_step_round_trip(setup):
    """With the D winds carried (OceanState.baro_ud/_vd), a barotropic call
    with a vanishing time step leaves the depth mean unchanged: no A->D->A
    round trip per step.  The retired stateless form re-lifted the whole
    field every call and lost 2.4 % of this wavenumber-4 KE per call at C12
    (test_lift_and_reconstruction_round_trip); here 5 calls lose < 1e-9."""
    grid, z, _ = setup
    # FV3's del-6 divergence damping acts once per ACOUSTIC SUBSTEP (not per
    # unit time), so it is switched off here to isolate the coupling
    cfg = _CFG._replace(barotropic_duo_d4_bg=0.0)
    core = DuoBarotropicCore(grid, cfg)
    st = _wn4_state(grid, z)
    st = seed_barotropic_dwinds(st, grid, z, cfg, core)
    f = jax.jit(lambda s: barotropic_substeps_fv3duo(
        s, 1.0e-6, 1, grid, z, cfg, core))
    st = f(st)                       # first call: depth mean -> c2l(D)
    ke0 = _ke(st, grid)
    for _ in range(5):
        st = f(st)
    assert abs(_ke(st, grid) / ke0 - 1.0) < 1e-9


def test_scan_matches_python_loop_and_restart_continues(setup, tmp_path):
    """The carried slots: (i) a lax.scan over OceanModel.step (after
    seed_carries) equals the Python loop; (ii) a run interrupted after 2
    steps, written with save_run_restart and resumed with load_run_restart
    into a cold (slot-less) template, continues bit-identically."""
    from legoesm.ocean.restart import load_run_restart, save_run_restart
    grid, z, _ = setup
    st0 = _wn4_state(grid, z)
    m = OceanModel(grid, z, _CFG)
    seeded = m.seed_carries(st0)
    assert seeded.baro_ud is not None and m.seed_carries(seeded) is seeded

    loop = seeded
    for _ in range(3):
        loop = m.step(loop, 600.0)
    scanned, _ = jax.lax.scan(lambda s, _: (m.step(s, 600.0), None),
                              seeded, None, length=3)
    for a, b in zip(jax.tree.leaves(loop), jax.tree.leaves(scanned)):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a),
                                   rtol=1e-12, atol=1e-15)

    s2 = m.step(m.step(seeded, 600.0), 600.0)
    path = save_run_restart(tmp_path / "r.npz", s2, step=2, time_days=0.0,
                            grid_type="cubed_sphere")
    resumed, _, _ = load_run_restart(path, st0, grid_type="cubed_sphere")
    assert resumed.baro_ud is not None
    a, b = m.step(s2, 600.0), m.step(resumed, 600.0)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
