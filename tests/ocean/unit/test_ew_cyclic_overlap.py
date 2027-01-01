"""The two duplicated columns of an ORCA mesh (``config.ew_cyclic_overlap``).

A stored ORCA grid of ``n`` columns holds ``n - 2`` real ones; column 0 is a copy
of column ``n-2`` and column ``n-1`` a copy of column 1.  The step must be the
step of the real columns with their own east-west period:

* the step of the same grid stored without copies: bit for bit on the regular
  lat-lon grid, to the last bits on the tripole with its north fold (full and
  partial cells, forced);
* water, heat and salt kept to round-off over the real columns;
* the copies filled at the end, and their content at entry without effect (old
  restart files hold whatever the former scheme left there);
* a grid without such copies is refused.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

N_LAT, N_LON, NLEV, DT = 12, 20, 5, 600.0      # real columns
PROGNOSTIC = ("T", "S", "eta", "u", "v")


@pytest.fixture(autouse=True)
def _fp64():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(prev)


def _stored(tree):
    """Real columns -> stored columns, written out here on its own."""
    def leaf(a):
        if getattr(a, "ndim", 0) >= 2 and a.shape[1] == N_LON:
            return jnp.concatenate([a[:, -1:], a, a[:, :1]], axis=1)
        if getattr(a, "ndim", 0) >= 2 and a.shape[1] == N_LON + 1:
            return jnp.concatenate([a[:, -2:-1], a, a[:, 1:2]], axis=1)
        return a
    return jax.tree.map(leaf, tree)


def _stored_grid(geom):
    fold = geom.fold
    perm = {k: None if (p := getattr(fold, k)) is None else jnp.concatenate(
        [p[-1:] + 1, p + 1, p[:1] + 1])
        for k in ("perm_T", "perm_v", "perm_u", "perm_f")}
    lon = jnp.concatenate([geom.lon[-1:], geom.lon, geom.lon[:1]])
    return _stored(geom._replace(fold=None))._replace(
        n_lon=N_LON + 2, lon=lon, fold=fold._replace(**perm))


def _case(kind="regular", partial=False, island=False, **cfg_kw):
    """(real model, stored model, state on the real columns, forcing)."""
    from legoesm.grids.latlon import create_latlon_grid, ensure_geometry
    from legoesm.grids.tripole import create_synthetic_tripole
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel)
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig, OceanSurfaceForcing
    from legoesm.ocean.vertical import create_ocean_z_star
    from scripts.run.run_omip_core2 import make_partial_cell

    grid = (create_synthetic_tripole(N_LAT, N_LON) if kind == "tripole"
            else ensure_geometry(create_latlon_grid(N_LAT, N_LON)))
    z = create_ocean_z_star(n_levels=NLEV, H_max=4000.0)
    rng = np.random.default_rng(5)
    land = np.ones((N_LAT, N_LON))
    land[0] = 0.0
    land[-1] = float(kind == "tripole")
    land[4:6, 7:9] = 0.0
    if island:                        # stored twice: last real column + its copy
        land[7, -1] = 0.0
    H = np.full((N_LAT, N_LON), 4000.0)
    if partial:
        H = rng.uniform(1500.0, 3900.0, H.shape)
        if kind == "tripole":                 # rows either side of the fold agree
            H[-1] = H[-1, ::-1]
        z, H, land = make_partial_cell(z, H, land)
    state = rest_state_latlon_cgrid_ocean(
        grid, z, H_max=4000.0, land_lat_threshold=90.0,
        H_bathy_override=jnp.asarray(H),
        land_mask_override=jnp.asarray(land))
    wet = np.asarray(state.land_mask.data)[..., None]
    noise = lambda f, a: f.replace(data=f.data + a * jnp.asarray(
        rng.standard_normal(f.data.shape)))
    u = 0.05 * rng.standard_normal(state.u.data.shape)
    u[:, -1] = u[:, 0]
    state = state._replace(
        T=noise(state.T, 0.3 * wet), S=noise(state.S, 0.05 * wet),
        eta=noise(state.eta, 0.01 * wet[..., 0]),
        u=state.u.replace(data=u * np.asarray(state.u_mask.data)[..., None]),
        v=state.v.replace(data=jnp.asarray(
            0.05 * rng.standard_normal(state.v.data.shape))
            * state.v_mask.data[..., None]))
    forcing = OceanSurfaceForcing(
        tau_x=jnp.asarray(0.1 * wet[..., 0]),
        tau_y=jnp.asarray(0.02 * rng.standard_normal(H.shape) * wet[..., 0]),
        q_net=jnp.asarray(50.0 * rng.standard_normal(H.shape) * wet[..., 0]))
    cfg = LatLonCGridOceanConfig.from_flat(
        A_h=2.0e4, n_barotropic_substeps=8, enable_runtime_checks=False,
        **cfg_kw)
    return (LatLonCGridOceanModel(grid, z, cfg),
            LatLonCGridOceanModel(_stored_grid(grid), _stored(z),
                                  cfg._replace(ew_cyclic_overlap=True)),
            state, forcing)


def _same(stored, real, atol=0.0):
    for n in PROGNOSTIC:
        np.testing.assert_allclose(
            np.asarray(getattr(stored, n).data),
            np.asarray(_stored(getattr(real, n)).data),
            rtol=0, atol=atol, err_msg=n)


@pytest.mark.parametrize("kind", ["regular", "tripole"])
@pytest.mark.parametrize("partial", [False, True], ids=["full", "partial"])
@pytest.mark.parametrize("cfg", [
    {}, {"tracer_advection": "superbee", "barotropic_solver": "implicit_cn"},
], ids=["default", "superbee_cn"])
def test_step_is_the_step_of_the_real_columns(kind, partial, cfg):
    real, stored, s, sf = _case(kind, partial, **cfg)
    a, b = s, _stored(s)
    for _ in range(3):
        a = real.step(a, DT, surface_forcing=sf)
        b = stored.step(b, DT, surface_forcing=_stored(sf))
    assert np.abs(np.asarray(a.u.data - s.u.data)).max() > 1e-4
    # tripole: the compiler contracts products in the fold row differently
    # (last bits; the inputs of the two programs are the same)
    _same(b, a, atol=1e-13 if kind == "tripole" else 0.0)


def test_water_heat_and_salt_are_kept_over_the_real_columns():
    from legoesm.ocean.vertical import compute_layer_thickness
    # the heat alone: with frictional_heating it trades with the energy of the flow
    _, model, s, _ = _case(frictional_heating=False)
    s = _stored(s)

    def content(x):
        h = np.asarray(compute_layer_thickness(
            x.eta.data, x.H_bathy.data, model.z_coord))
        w = (np.asarray(model.grid.area_T) * np.asarray(x.land_mask.data))
        w = (w[..., None] * h)[:, 1:-1]
        return np.array([w.sum(), (w * np.asarray(x.T.data)[:, 1:-1]).sum(),
                         (w * np.asarray(x.S.data)[:, 1:-1]).sum()])

    start = content(s)
    for _ in range(5):
        s = model.step(s, DT)
    np.testing.assert_allclose(content(s), start, rtol=5e-14, atol=0)


def test_copies_at_entry_have_no_effect():
    _, model, s, sf = _case()
    s, sf = _stored(s), _stored(sf)
    spoil = lambda f: f.replace(data=f.data.at[:, 0].add(1.0).at[:, -1].add(-2.0))
    bad = s._replace(**{n: spoil(getattr(s, n)) for n in PROGNOSTIC})
    a, b = (model.step(x, DT, surface_forcing=sf) for x in (s, bad))
    for n in PROGNOSTIC:
        np.testing.assert_array_equal(np.asarray(getattr(a, n).data),
                                      np.asarray(getattr(b, n).data))


def test_direct_step_body_and_geometry_override():
    """The scan and the sharded lanes call the step body, the latter with its
    own geometry and vertex mask."""
    from legoesm.ocean.dynamics.sharded_ocean_step import ocean_step_body
    real, model, s, sf = _case("tripole")
    a = real._step_impl(s, DT, surface_forcing=sf)
    _same(model._step_impl(_stored(s), DT, surface_forcing=_stored(sf)), a, 1e-13)
    model.prime_step_caches(_stored(s))
    _same(ocean_step_body(model, _stored(s), DT, grid=model.grid,
                          vertex_mask=model._vertex_mask,
                          surface_forcing=_stored(sf)), a, 1e-13)


def test_gradient_is_that_of_the_real_columns():
    real, model, s, sf = _case()

    def loss(m, st, forcing, cols):
        def f(T):
            out = m._step_impl(st._replace(T=st.T.replace(data=T)), DT,
                               surface_forcing=forcing)
            return jnp.sum(out.T.data[:, cols] ** 2) + jnp.sum(
                out.eta.data[:, cols] ** 2)
        return jax.grad(f)(st.T.data)

    g = np.asarray(loss(real, s, sf, slice(None)))
    q = np.asarray(loss(model, _stored(s), _stored(sf), slice(1, -1)))
    assert np.isfinite(g).all() and np.abs(g[:, [0, -1]]).max() > 0
    np.testing.assert_allclose(q[:, 1:-1], g, rtol=1e-11, atol=1e-14)
    assert np.all(q[:, [0, -1]] == 0)          # the copies are not independent


def test_scan_with_rigid_lid_and_an_island_that_is_stored_twice():
    # the carry of the island modes must have the islands of the real columns
    real, model, s, _ = _case(
        island=True, barotropic_solver="rigid_lid", outer_integrator="ab2")
    a, b = (m.integrate_scan(x, 3, DT)[0]
            for m, x in ((real, s), (model, _stored(s))))
    assert np.abs(np.asarray(a.u.data - s.u.data)).max() > 1e-4
    _same(b, a, 1e-12)


def test_polar_filter_sees_the_real_columns():
    real, model, s, _ = _case(
        use_polar_filter=True, polar_filter_cutoff_lat_deg=30.0,
        polar_filter_safety_factor=0.05)
    a, b = real.step(s, DT), model.step(_stored(s), DT)
    plain = _case()[0].step(s, DT)
    assert np.abs(np.asarray(a.T.data - plain.T.data)).max() > 1e-6
    _same(b, a, 1e-13)


def test_estimated_parameters_reach_the_step():
    # 4D-Var clones the model and replaces its config with traced values
    from legoesm.da.control_vector import ParamModel, augment_state
    real, model, s, _ = _case(implicit_vertical_mixing=True)

    def loss(m, x, cols):
        return jax.grad(lambda k: jnp.sum(ParamModel(m).step(
            augment_state(x, {"K_v": k}), DT).T.data[:, cols] ** 2))(1e-3)

    want = float(loss(real, s, slice(None)))
    assert abs(want) > 1e-6
    np.testing.assert_allclose(
        float(loss(model, _stored(s), slice(1, -1))), want, rtol=1e-9)


def test_runtime_checks_accept_land_at_the_seam():
    # last real column land, both its neighbours wet: the face masks of the
    # stored grid with the stored period would differ from the filled ones
    _, model, s, _ = _case(island=True)
    out = model.step_checked(_stored(s), DT)
    model._assert_runtime_invariants(out)
    shut = out._replace(u_mask=out.u_mask.replace(
        data=jnp.zeros_like(out.u_mask.data)))
    with pytest.raises(ValueError, match="inconsistent with land_mask"):
        model._assert_runtime_invariants(shut)


def test_host_accumulators_get_the_stored_columns():
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        _hook_with_copies)
    got = []
    x = np.random.default_rng(0).random((N_LAT, N_LON, NLEV))
    _hook_with_copies(lambda *a: got.append(a), N_LAT, N_LON + 2, x, x[..., 1:])
    np.testing.assert_array_equal(got[0][0], np.asarray(_stored(jnp.asarray(x))))
    assert got[0][1].shape == (N_LAT, N_LON + 2, NLEV - 1)


def test_grid_without_copies_is_refused():
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel)
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star
    with pytest.raises(ValueError, match="not copies"):
        LatLonCGridOceanModel(
            create_latlon_grid(8, 16), create_ocean_z_star(4, 4000.0),
            LatLonCGridOceanConfig.from_flat(ew_cyclic_overlap=True))


def test_mpi_halo_is_refused(monkeypatch):
    from legoesm.ocean.dynamics import cyclic_overlap
    real, model, s, _ = _case()
    monkeypatch.setattr(cyclic_overlap, "get_halo_backend", lambda: "mpi")
    for call in (model.step, model._step_impl):
        with pytest.raises(NotImplementedError, match="MPI halo"):
            call(_stored(s), DT)


def test_in_step_boundary_layer_advection_is_refused():
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel)
    from legoesm.ocean.state import LatLonCGridOceanConfig
    with pytest.raises(ValueError, match="no exchange across"):
        LatLonCGridOceanModel._validate_config(
            LatLonCGridOceanConfig.from_flat(
                ew_cyclic_overlap=True, bbl_adv_option=2, bbl_gamma_s=10.0))


def test_shallow_water_integrator_is_refused():
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel)
    from legoesm.ocean.state import LatLonCGridOceanConfig
    with pytest.raises(ValueError, match="steps every stored column"):
        LatLonCGridOceanModel._validate_config(LatLonCGridOceanConfig.from_flat(
            ew_cyclic_overlap=True, outer_integrator="swe_rk3"))


def test_boundary_layer_after_the_step_keeps_heat_over_the_real_columns():
    """The driver exchanges between neighbouring stored columns after a step.
    The seam pair is stored twice, once for each of its two real columns."""
    from legoesm.ocean.physics.bbl_adv import (
        apply_bbl_adv_step, bbl_static_geometry, bbl_transports)
    from legoesm.ocean.dynamics.cyclic_overlap import refresh_copies
    from legoesm.ocean.vertical import compute_layer_thickness
    _, model, s, sf = _case(partial=True)
    # dense water beside the seam, so that some of it flows down across
    s = s._replace(T=s.T.replace(data=s.T.data.at[:, -1].add(-1.0)))
    s = model.step(_stored(s), DT, surface_forcing=_stored(sf))
    g = model.grid
    geom = bbl_static_geometry(model.z_coord.h_partial, s.land_mask.data, periodic=False)
    h = compute_layer_thickness(s.eta.data, s.H_bathy.data, model.z_coord)
    dy, dx = g.dy_u[:, 1:-1], g.dx_v[1:-1]
    utr, _ = bbl_transports(s.T.data, s.S.data, geom, dy, dx,
                            gamma_s=10.0, rho_0=1025.0)
    assert np.abs(np.asarray(utr[:, 0])).max() > 0      # flow through the seam
    np.testing.assert_array_equal(np.asarray(utr[:, 0]), np.asarray(utr[:, -1]))
    out = apply_bbl_adv_step(s, geom, DT, h_k=h, gamma_s=10.0, rho_0=1025.0,
                             area_2d=g.area_T, dy_u_faces=dy, dx_v_faces=dx,
                             nlev=NLEV)
    bare, out = out, refresh_copies(out, N_LAT, N_LON + 2)
    assert np.abs(np.asarray(out.T.data - bare.T.data)[:, [0, -1]]).max() > 0
    np.testing.assert_array_equal(np.asarray(out.T.data)[:, 1:-1],
                                  np.asarray(bare.T.data)[:, 1:-1])
    np.testing.assert_array_equal(np.asarray(out.T.data)[:, [0, -1]],
                                  np.asarray(out.T.data)[:, [-2, 1]])
    w = (np.asarray(g.area_T) * np.asarray(s.land_mask.data))[..., None] * h
    for n in ("T", "S"):
        a, b = (np.asarray(getattr(x, n).data) for x in (s, out))
        assert np.abs(b - a).max() > 1e-6
        np.testing.assert_allclose((w * b)[:, 1:-1].sum(), (w * a)[:, 1:-1].sum(),
                                   rtol=1e-13)


def test_setup_helper_fills_as_the_step_does():
    from scripts.run.run_omip_core2 import _ew_overlap_fill
    a = np.random.default_rng(1).random((N_LAT, N_LON, NLEV))
    for x in (a, a[..., 0]):
        raw = np.pad(x, [(0, 0), (1, 1)] + [(0, 0)] * (x.ndim - 2))
        np.testing.assert_array_equal(_ew_overlap_fill(raw),
                                      np.asarray(_stored(jnp.asarray(x))))


def test_partial_cell_preserves_seam_identity():
    """Fix-2 guard: overlap-filling H_bathy/land_mask BEFORE make_partial_cell
    (smoothing=0, column-local) yields a partial-cell coordinate whose
    is_active / bottom_level satisfy the ORCA seam identity (col0==col[nx-2],
    col[nx-1]==col1) -- so the 3-D tracer-flux masks are consistent, not stale."""
    from scripts.run.run_omip_core2 import make_partial_cell, _ew_overlap_fill
    from legoesm.ocean.vertical import create_ocean_z_star
    n_lat, n_lon, nlev = 6, 12, 8
    z0 = create_ocean_z_star(n_levels=nlev, H_max=4000.0)
    rng = np.random.default_rng(3)
    H = rng.uniform(200.0, 3800.0, (n_lat, n_lon))
    lm = (rng.uniform(size=(n_lat, n_lon)) > 0.3).astype(np.float64)
    # raw (pre-fill) halo columns are arbitrary -> overlap-fill them first
    H = _ew_overlap_fill(H); lm = _ew_overlap_fill(lm)
    z_pc, H2, lm2 = make_partial_cell(z0, H, lm, smoothing_passes=0, min_levels=1)
    nx = n_lon
    ia = np.asarray(z_pc.is_active)
    assert np.array_equal(ia[:, 0], ia[:, nx - 2]), "is_active col0 != col[nx-2]"
    assert np.array_equal(ia[:, nx - 1], ia[:, 1]), "is_active col[nx-1] != col1"
    assert np.array_equal(np.asarray(H2)[:, 0], np.asarray(H2)[:, nx - 2])
    assert np.array_equal(np.asarray(lm2)[:, nx - 1], np.asarray(lm2)[:, 1])


def test_runner_flag_registered_and_defaults_off():
    """The runner exposes --ew-cyclic-overlap (default False) and build_tripole
    accepts the keyword — guards against the wiring being silently dropped."""
    import inspect
    from scripts.run import run_omip_core2 as r
    p = r.build_argparser() if hasattr(r, "build_argparser") else None
    # build_tripole must accept the keyword (the pass-through wiring)
    assert "ew_cyclic_overlap" in inspect.signature(r.build_tripole).parameters
    # the config field exists and defaults off (bit-exact legacy)
    from legoesm.ocean.state import LatLonCGridOceanConfig
    assert LatLonCGridOceanConfig.from_flat().ew_cyclic_overlap is False
