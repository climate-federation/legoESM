"""ICON-NH through the ModelDriver: the nonhydrostatic COLUMN lane
(``dycore.column_lane`` with ``discretization='icon'`` on ``grid_type='mpas'``).

Smoke (setup + run, the driver's grid IS the ICON triangles' mesh, physics
coupled through ICON's own pressures, air mass conserved to round-off with no
fixer), the refusals, the physics-increment arithmetic, and the restart:
a run resumed from the day-1 checkpoint ends BITWISE on the continuous run's
native state."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.dynamics.gcm.icon_nh_column import (  # noqa: E402
    ICONColumnModel, ICONColumnState, ICONPressureCoord, cell_wind, edge_normal_tendency,
)
from legoesm.core.state import MPAS_SFC_DIAG_EXTRA_KEYS  # noqa: E402

RES, NLEV, DT = 2, 8, 1800.0


def _cfg(out, **over):
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
    dt = over.pop("dt", DT)
    dycore = DycoreConfig(model_type="nonhydrostatic", discretization="icon", dt=dt,
                          column_lane=over.pop("column", True), fix_mass=False,
                          energy_fixer=False)
    base = dict(grid=GridConfig(grid_type="mpas", resolution=RES, nlev=NLEV),
                dycore=dycore, days=over.pop("days", 3 * dt / 86400.0),
                radiation=over.pop("radiation", "gray"), convection="none",
                microphysics="none", turbulence="none", gravity_wave_drag="none",
                precision="fp64",
                output=OutputConfig(diag_days=0,
                                    checkpoint_days=over.pop("checkpoint_days", 0),
                                    output_dir=str(out)))
    base.update(over)
    return ExperimentConfig(**base)


def _driver(out, **over):
    from legoesm.driver.model_driver import ModelDriver
    drv = ModelDriver(_cfg(out, **over), output_dir=out)
    drv.setup()
    return drv


def test_driver_runs_the_icon_column_lane(tmp_path):
    drv = _driver(tmp_path)
    m0 = float(drv.model.compute_dry_mass(drv.state))
    assert drv.run() == "COMPLETED"
    assert isinstance(drv.model, ICONColumnModel)
    assert isinstance(drv.state, ICONColumnState)
    assert drv.grid is drv.model.mesh and drv.sigma is drv.model.sigma_coord
    assert drv.grid.nCells == drv.model.grid.n_cells == 2 * (10 * 4 ** RES + 2) - 4
    nat = drv.state.native
    for k in ("vn", "w", "rho", "exner", "theta_v"):
        assert np.isfinite(np.asarray(getattr(nat, k))).all(), k
    # physics ran (gray radiation heats/cools the rest state) ...
    T0 = drv._state_template.T.data
    assert float(jnp.abs(drv.state.T.data - T0).max()) > 0.0
    # ... and the air mass is ICON's, exact to round-off (no fixer)
    assert abs(float(drv.model.compute_dry_mass(drv.state)) / m0 - 1.0) < 1e-13
    # the view's p_s is the bottom half level of the exact layer masses
    p_half = drv.model.pressure_coord(nat).pressure_at_half(drv.state.p_s.data)
    np.testing.assert_allclose(np.asarray(p_half[:, -1]), np.asarray(drv.state.p_s.data),
                               rtol=1e-15)


def test_physics_increments_are_icon_slow_physics(tmp_path):
    """Uniform heating ``dT`` adds ``c_p dT dt`` of internal energy at fixed
    density (rho untouched, T up by c_p/c_v dT dt); a uniform eastward
    tendency lands on the edge normals; the pressure coordinate refuses a
    p_s it was not built for."""
    from legoesm import constants
    from legoesm.core.state import HydrostaticTendencies
    drv = _driver(tmp_path)
    col, nat = drv.model, drv.state.native
    shp = nat.rho.shape
    tend = HydrostaticTendencies(du_dt=jnp.full(shp, 1e-4), dv_dt=jnp.zeros(shp),
                                 dp_s_dt=None, dphis_dt=None,
                             dT_dt=jnp.full(shp, 1e-5))
    new = col.apply_tendencies(nat, tend, DT)
    np.testing.assert_array_equal(np.asarray(new.rho), np.asarray(nat.rho))
    dT = np.asarray(new.theta_v * new.exner - nat.theta_v * nat.exner)
    np.testing.assert_allclose(dT, constants.c_pd / constants.c_vd * 1e-5 * DT,
                               rtol=1e-10)
    coord = col.pressure_coord(nat)
    assert isinstance(coord, ICONPressureCoord)
    with pytest.raises(ValueError, match="per column"):
        coord.pressure_at_full(jnp.asarray(1e5))
    # the view's p_s returns the state's pressures exactly; another per-column
    # p_s scales them (sigma-like), never silently the cached ones
    ps = drv.state.p_s.data
    ph = coord.pressure_at_half(ps)
    m = col.dyn.metrics
    dp = constants.g * np.asarray(nat.rho * m.ddqz_z_full)
    np.testing.assert_allclose(np.asarray(ph[:, 1:] - ph[:, :1]), np.cumsum(dp, axis=1),
                               rtol=1e-12)
    with pytest.raises(AttributeError, match="per-column"):
        coord.dsigma
    np.testing.assert_allclose(np.asarray(coord.pressure_at_half(0.9 * ps)),
                               0.9 * np.asarray(ph), rtol=1e-15)


def test_physics_pressures_stay_one_ordered_column_under_local_heating(tmp_path):
    """Heat one interior layer strongly at fixed density: full levels stay
    strictly between their half levels, the half levels' differences are the
    exact layer masses ``g rho dz``, and the top half level is positive."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.icon_nh import add_heat_at_fixed_density
    drv = _driver(tmp_path)
    col, nat = drv.model, drv.state.native
    k = NLEV // 2
    th, ex, _ = add_heat_at_fixed_density(nat.theta_v, nat.exner,
                                          jnp.zeros_like(nat.rho).at[:, k].set(constants.c_vd * 20.0))
    hot = nat._replace(theta_v=th, exner=ex)
    view = col.column_view(hot)
    coord = col.pressure_coord(hot)
    pf = np.asarray(coord.pressure_at_full(view.p_s.data))
    ph = np.asarray(coord.pressure_at_half(view.p_s.data))
    assert (ph[:, 0] > 0).all()
    assert (ph[:, :-1] < pf).all() and (pf < ph[:, 1:]).all()
    np.testing.assert_allclose(np.diff(ph, axis=1),
                               constants.g * np.asarray(hot.rho * col.dyn.metrics.ddqz_z_full),
                               rtol=1e-12)
    np.testing.assert_allclose(pf, 0.5 * (ph[:, :-1] + ph[:, 1:]), rtol=1e-14)


def test_wind_transfer_is_frame_consistent_near_the_pole(tmp_path):
    """Solid-body rotation about an axis tilted 80 deg (flow across the pole):
    the cell view of its edge normals and the edge projection of its cell
    tendencies match the analytic field (to the interpolation error), with
    no frame-mixing error at the polar cells."""
    drv = _driver(tmp_path)
    g = drv.model.grid
    axis = np.array([np.cos(np.radians(80.0)), 0.0, np.sin(np.radians(80.0))])

    def vel(xyz):
        return 20.0 * np.cross(axis, np.asarray(xyz))

    def en(lat, lon):
        lat, lon = np.asarray(lat), np.asarray(lon)
        e = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], 1)
        n = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], 1)
        return e, n
    ve = vel(g.edge_xyz)
    vn = jnp.asarray((ve * np.asarray(g.primal_normal_xyz)).sum(1))[:, None]
    vc = vel(g.cell_xyz)
    e, n = en(g.cell_lat, g.cell_lon)
    u_ex, v_ex = (vc * e).sum(1), (vc * n).sum(1)
    u, v = cell_wind(vn, g)
    err = np.hypot(np.asarray(u[:, 0]) - u_ex, np.asarray(v[:, 0]) - v_ex)
    polar = np.abs(np.asarray(g.cell_lat)) > np.radians(75.0)
    assert polar.any()
    # measured 0.106 / polar 0.042 m/s (frame-mixing average: 0.553 m/s)
    assert err.max() < 0.2 and err[polar].max() < 0.1, err.max()
    dvn = edge_normal_tendency(jnp.asarray(u_ex)[:, None], jnp.asarray(v_ex)[:, None], g)
    err_e = np.abs(np.asarray(dvn[:, 0]) - np.asarray(vn[:, 0]))
    # exact for a rigid rotation (measured 1.2e-14; frame mixing: 0.72 m/s)
    assert err_e.max() < 1e-10, err_e.max()


@pytest.mark.parametrize("over, frag", [
    (dict(microphysics="morrison"), "sedimentation fluxes"),
    (dict(column=False), "column_lane=True"),
    (dict(ic="standard"), "ic='standard'"),
    # the moist lane needs reported sedimentation fluxes (owner decision)
    (dict(microphysics="kessler", convection="sbm"), "sedimentation fluxes"),
    (dict(microphysics="kessler", turbulence="louis"), "sedimentation fluxes"),
    # icon_tmx is exempt itself (user decision 2026-12-22), what runs next to it is not
    (dict(microphysics="kessler", turbulence="icon_tmx", convection="sbm"), "sedimentation fluxes"),
    (dict(turbulence="icon_tmx"), "sedimentation fluxes"),
    (dict(microphysics="sundqvist"), "sedimentation fluxes"),
    (dict(microphysics="kessler", physics_update_steps=2, rad_update_steps=2),
     "no longer match the water moved"),
])
def test_refusals(tmp_path, over, frag):
    from legoesm.driver.model_driver import ModelDriver
    drv = ModelDriver(_cfg(tmp_path, **over), output_dir=tmp_path)
    with pytest.raises((ValueError, NotImplementedError), match=frag):
        drv.setup()


@pytest.mark.parametrize("source", ["gaussian", "file"])
def test_terrain_reaches_the_dynamics(tmp_path, source):
    """The driver's terrain product is the SLEVE surface (was refused): the
    metrics' terrain is ``_phis_data / g``, the view's phis is it, and the
    isothermal rest state over it runs with the air mass exact.  ``file``:
    an elevation file binned onto the triangles (exact triangle ownership)."""
    from legoesm import constants
    topography = source
    if source == "file":
        from tests.atmosphere.hydrostatic.unit.test_fv3_duo_column import (
            _write_elevation_file)
        topography = str(tmp_path / "elev.nc")
        _write_elevation_file(topography)
    drv = _driver(tmp_path, topography=topography)
    z_s = np.asarray(drv._phis_data) / constants.g
    assert z_s.max() > 1000.0
    m = drv.model.dyn.metrics
    np.testing.assert_allclose(np.asarray(m.topography), z_s, rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(m.z_ifc)[:, -1], z_s, rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(drv.state.phis.data),
                               np.asarray(drv._phis_data), rtol=1e-14)
    m0 = float(drv.model.compute_dry_mass(drv.state))
    assert drv.run() == "COMPLETED"
    for k in ("vn", "w", "rho", "exner", "theta_v"):
        assert np.isfinite(np.asarray(getattr(drv.state.native, k))).all(), k
    assert abs(float(drv.model.compute_dry_mass(drv.state)) / m0 - 1.0) < 1e-13


@pytest.mark.parametrize("moist", [False, True])
def test_era5_ic_through_the_driver(tmp_path, monkeypatch, caplog, moist):
    """ic='era5' (was refused) over terrain: an isothermal ERA5 store lands
    as the isothermal rest state's mass field on the triangles' heights, its
    winds through ICON's physics-wind map (exact, see
    tests/unit/test_era5_icon_height_columns.py); moist: ERA5's vapour is the
    q_v tracer and the view's T is the store's."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic
    from legoesm.training import era5_to_state as e2s
    from legoesm.thermo import virtual_temperature
    # B30: approved synthetic humidity and both geographic wind components.
    T0, P0, q = 230.0, 1.0e5, (4e-5 if moist else 0.0)   # ~50 % RH at 230 K: no rain
    Tv = float(virtual_temperature(T0, q))
    plev = 100.0 * np.array([50, 100, 200, 300, 500, 700, 850, 1000.0])
    lat = np.linspace(-np.pi / 2, np.pi / 2, 61)
    lon = np.linspace(0.0, 2 * np.pi * (1 - 1 / 120), 120)
    shp = (61, 120, plev.size)
    phis = 300.0 * constants.g
    la, lo = lat[:, None, None], lon[None, :, None]
    slab = e2s.ERA5Slice(
        T=np.full(shp, T0), u=np.broadcast_to(10.0 * np.cos(la), shp).copy(),
        v=np.broadcast_to(5.0 * np.cos(la) * np.sin(lo), shp).copy(), q=np.full(shp, q),
        p_s=np.full(shp[:2], P0 * np.exp(-phis / (constants.R_d * Tv))),
        sst=np.full(shp[:2], T0), phis=np.full(shp[:2], phis), lat=lat, lon=lon,
        plev_Pa=plev)
    seen = {}

    def fake_load(path, year, **kw):
        seen["args"] = (path, year)
        return slab

    monkeypatch.setattr(e2s, "load_era5_ic", fake_load)
    # dt 1800 s, above the surface exchange's relaxation time on ICON's 50 m
    # bottom layer (tau ~ 740 s): the explicit kick overshot T_sfc to 408 K here;
    # the lane's implicit bulk exchange must not (docs/icon_nh.md).  The ~70 K
    # air-sea gap is the fixture's design (230 K slab vs analytical SST)
    over = dict(topography="gaussian", ic="era5", ic_path="stub.zarr")
    if moist:
        over["microphysics"] = "kessler"
    import logging
    import json
    caplog.set_level(logging.INFO)
    drv = _driver(tmp_path, **over)
    records = [r.message.removeprefix("ERA5_START_INVENTORY ") for r in caplog.records
               if r.message.startswith("ERA5_START_INVENTORY ")]
    assert len(records) == 1
    inventory = json.loads(records[0])
    np.testing.assert_allclose(inventory["stages"]["model"]["dry_air_kg"],
                               float(drv.model.compute_dry_mass(drv.state)), rtol=1e-12)
    assert inventory["nlev"] == NLEV
    assert seen["args"] == ("stub.zarr", drv.config.start_year)
    col = drv.model
    m = col.dyn.metrics
    p_s = P0 * np.exp(-constants.g * np.asarray(m.topography) / (constants.R_d * Tv))

    def p_of_z(z):
        return p_s[:, None] * np.exp(-constants.g * (z - np.asarray(m.topography)[:, None])
                                     / (constants.R_d * Tv))

    ref = ic.rest_state(col.grid, m, p_of_z=p_of_z, T_of_z=lambda z: np.full_like(z, Tv))
    nat = drv.state.native
    # Finite-lid IC audit (not a conservation claim): compare the actual
    # rho*dz inventory and physics p_s with the independent analytic column.
    # The hydrostatic adjustment/point sampling defects remain open (#2806).
    import json
    area = np.asarray(col.grid.cell_area)
    mass = np.asarray(nat.rho * m.ddqz_z_full).sum(axis=1)
    p_top = p_of_z(np.asarray(m.z_ifc)[:, :1])[:, 0]
    target_mass = (p_s - p_top) / constants.g
    q_native = np.asarray(nat.tracers[:, :, 0]) if moist else np.zeros_like(nat.rho)
    water = (np.asarray(nat.rho * m.ddqz_z_full) * q_native).sum(axis=1)
    target_water = q * target_mass
    residuals = {"total_mass_kg_m2": mass - target_mass,
                 "water_kg_m2": water - target_water,
                 "dry_mass_kg_m2": mass - water - (target_mass - target_water),
                 "surface_pressure_Pa": np.asarray(drv.state.p_s.data) - p_s}
    audit = {"moist": moist, "n_columns": int(mass.size),
             "target_mass_kg_m2": float(np.sum(area * target_mass) / area.sum()),
             "fixture": f"isothermal-{T0}K-P0-{P0}Pa-q-{q}-RES-{RES}-NLEV-{NLEV}"}
    for key, value in residuals.items():
        audit[key] = float(np.sum(area * value) / area.sum())
        audit[key + "_max_abs"] = float(np.max(np.abs(value)))
    print("\nIC_BUDGET " + json.dumps(audit, sort_keys=True))
    for k in ("rho", "exner"):
        np.testing.assert_allclose(np.asarray(getattr(nat, k)),
                                   np.asarray(getattr(ref, k)), rtol=1e-12, err_msg=k)
    np.testing.assert_allclose(np.asarray(drv.state.T.data), T0, rtol=1e-12)
    # winds: ICON's physics-wind map of the columns' (east, north) wind
    col_uv = drv._era5_height_columns(col.grid.cell_lat, col.grid.cell_lon, m.topography,
                                      m.z_mc, moist=moist)
    np.testing.assert_allclose(
        np.asarray(nat.vn),
        np.asarray(edge_normal_tendency(col_uv["u"], col_uv["v"], col.grid)),
        rtol=1e-12, atol=1e-12)
    assert float(np.abs(np.asarray(nat.vn)).max()) > 1.0
    # Each nonzero component must arrive independently; a shared regrid
    # accidentally dropping v cannot pass by supplying the same wrong answer.
    from legoesm.grids.regridding import compute_latlon_to_voronoi_weights, regrid_scalar
    weights = compute_latlon_to_voronoi_weights(lat, lon, col.grid.cell_lat, col.grid.cell_lon)
    for key in ("u", "v"):
        expected = np.asarray(regrid_scalar(jnp.asarray(getattr(slab, key)), weights))[:, :1]
        np.testing.assert_allclose(col_uv[key], np.broadcast_to(expected, col_uv[key].shape),
                                   rtol=1e-12, atol=1e-12)
        component = edge_normal_tendency(col_uv[key] if key == "u" else np.zeros_like(col_uv[key]),
                                        col_uv[key] if key == "v" else np.zeros_like(col_uv[key]),
                                        col.grid)
        assert float(np.abs(np.asarray(component)).max()) > 1.0
    if moist:
        assert col.moist
        np.testing.assert_allclose(np.asarray(drv.state.tracers["q_v"].data), q, rtol=1e-12)
        for nm in col.tracer_names:
            if nm != "q_v":
                assert float(np.abs(np.asarray(drv.state.tracers[nm].data)).max()) == 0.0
    assert drv.run() == "COMPLETED"
    for k in ("vn", "w", "rho", "exner", "theta_v"):
        assert np.isfinite(np.asarray(getattr(drv.state.native, k))).all(), k
    if not moist:
        # the surface exchange ran: same run without it (radiation and dynamics
        # alone also warm the layer) leaves the bottom layer clearly colder
        (tmp_path / "off").mkdir()
        off = _driver(tmp_path / "off", surface_bulk_scheme="none", **over)
        assert off.run() == "COMPLETED"
        gap = (np.asarray(drv.state.T.data)[:, -1]
               - np.asarray(off.state.T.data)[:, -1])
        assert float(gap.max()) > 1.0, float(gap.max())


def test_restart_is_bitwise(tmp_path):
    """2 days straight vs 1 day + checkpoint + 1 resumed day: the final
    native ICON state is bitwise identical."""
    runs = {}
    for name, days in (("c", 2.0), ("a", 1.0)):
        d = tmp_path / name
        d.mkdir()
        drv = _driver(d, days=days, checkpoint_days=1)
        assert drv.run() == "COMPLETED"
        runs[name] = drv
    ck = tmp_path / "a" / "checkpoint_day_0001.npz"
    with np.load(ck) as f:
        assert str(f["iconcol_schema"]) == "iconcol_ckpt_v1"
    b = tmp_path / "b"
    b.mkdir()
    drv_b = _driver(b, days=1.0, checkpoint_days=1)
    step, day = drv_b.load_checkpoint(ck)
    assert step == int(86400 / DT)
    assert drv_b.run(start_step=step, start_day=day) == "COMPLETED"
    nc, nb = runs["c"].state.native, drv_b.state.native
    for k in ("vn", "w", "rho", "exner", "theta_v", "exner_pr", "ddt_w_adv",
              "initial"):
        np.testing.assert_array_equal(np.asarray(getattr(nb, k)),
                                      np.asarray(getattr(nc, k)), err_msg=k)
    # a foreign (non-ICON) checkpoint is refused (the writing run's manifest
    # beside the edited copies: the reproducibility guard passes, the ICON
    # checks are what refuse)
    import shutil
    shutil.copy(tmp_path / "a" / "run_manifest.json", tmp_path / "run_manifest.json")
    bad = tmp_path / "bad.npz"
    with np.load(ck) as f:
        np.savez(bad, **{k: f[k] for k in f.files if not k.startswith("iconcol_")})
    drv_x = _driver(tmp_path / "x", days=1.0)
    with pytest.raises(ValueError, match="ICON-NH"):
        drv_x.load_checkpoint(bad)
    # a same-shape checkpoint of another mesh ordering / level set is refused
    other = tmp_path / "other.npz"
    with np.load(ck) as f:
        np.savez(other, **{**{k: f[k] for k in f.files},
                           "iconcol_grid_digest": np.asarray("0" * 64)})
    with pytest.raises(ValueError, match="digest"):
        drv_x.load_checkpoint(other)


def test_restart_without_64_bits(tmp_path):
    """The heat that fp32 cannot store yet (``heat_lo``) is in the checkpoint;
    one written before the slot existed starts it at zero."""
    with jax.enable_x64(False):
        runs = {}
        for name, days in (("c", 2.0), ("a", 1.0)):
            runs[name] = _driver(tmp_path / name, days=days, checkpoint_days=1, precision="fp32")
            assert runs[name].run() == "COMPLETED"
        ck = tmp_path / "a" / "checkpoint_day_0001.npz"
        b = _driver(tmp_path / "b", days=1.0, checkpoint_days=1, precision="fp32")
        step, day = b.load_checkpoint(ck)
        assert b.run(start_step=step, start_day=day) == "COMPLETED"
        for k in ("vn", "w", "rho", "exner", "theta_v", "heat_lo"):
            x, y = (np.asarray(getattr(r.state.native, k)) for r in (b, runs["c"]))
            assert x.dtype == np.float32 and np.abs(x).max() > 0.0
            np.testing.assert_array_equal(x, y, err_msg=k)
        import shutil
        shutil.copy(tmp_path / "a" / "run_manifest.json", tmp_path / "run_manifest.json")
        with np.load(ck) as f:
            np.savez(tmp_path / "old.npz", **{k: f[k] for k in f.files if k != "iconcol_heat_lo"})
        old = _driver(tmp_path / "o", days=1.0, precision="fp32")
        old.load_checkpoint(tmp_path / "old.npz")
        assert not np.any(np.asarray(old.state.native.heat_lo))


# --------------------------------------------------------------------------- #
# moist lane
# --------------------------------------------------------------------------- #

def _masses(col, nat):
    g, m = col.grid, col.dyn.metrics
    dm = np.asarray(g.cell_area[:, None] * m.ddqz_z_full * nat.rho)
    idx = [i for i, nm in enumerate(col.tracer_names) if nm.startswith("q_")]
    qt = np.asarray(nat.tracers)[:, :, idx].sum(axis=2)
    return dm, dm * (1.0 - qt)


def test_moist_water_tendencies_need_sedimentation_fluxes(tmp_path):
    """Water tendencies without the scheme's sedimentation fluxes would move
    water between layers at fixed winds (momentum not carried): refused.
    Heat-only increments keep the native state bitwise where zero and touch
    only the heated cell."""
    from legoesm.core.state import HydrostaticTendencies
    drv = _driver(tmp_path, microphysics="kessler")
    col, nat = drv.model, drv.state.native
    assert col.moist and col.tracer_names == ("q_v", "q_c", "q_r")
    shp = nat.rho.shape
    tt = {"q_v": jnp.full(shp, -1e-8), "q_c": jnp.full(shp, 1e-8)}
    tend = HydrostaticTendencies(du_dt=None, dv_dt=None, dT_dt=jnp.full(shp, 1e-5),
                                 dp_s_dt=None, dphis_dt=None, tracer_tendencies=tt)
    with pytest.raises(ValueError, match="sedimentation fluxes"):
        col.apply_tendencies(nat, tend, DT)
    zero = HydrostaticTendencies(du_dt=None, dv_dt=None, dT_dt=jnp.zeros(shp),
                                 dp_s_dt=None, dphis_dt=None, tracer_tendencies={})
    same = col.apply_tendencies(nat, zero, DT)
    for k in ("rho", "exner", "theta_v", "exner_pr", "tracers"):
        np.testing.assert_array_equal(np.asarray(getattr(same, k)).view(np.int64),
                                      np.asarray(getattr(nat, k)).view(np.int64))
    one = zero._replace(dT_dt=jnp.zeros(shp).at[3, 4].set(1e-5))
    mixed = col.apply_tendencies(nat, one, DT)
    mask = np.ones(shp, bool)
    mask[3, 4] = False
    for k in ("rho", "exner", "theta_v", "exner_pr"):
        a_, b_ = np.asarray(getattr(mixed, k)), np.asarray(getattr(nat, k))
        np.testing.assert_array_equal(a_[mask].view(np.int64), b_[mask].view(np.int64))
    assert np.asarray(mixed.exner)[3, 4] != np.asarray(nat.exner)[3, 4]


def test_init_uses_the_configured_temperature(tmp_path):
    """The fresh IC starts isothermal at the run's ``T_init``, not the lane's
    own 300 K default (ICON's hydrostatic adjustment then moves T by
    about 1 K)."""
    drv = _driver(tmp_path, T_init=250.0)
    T = np.asarray(drv.state.T.data)
    assert np.abs(T - 250.0).max() < 2.0, (T.min(), T.max())


def test_default_ic_placeholder_is_announced_2853(tmp_path, caplog):
    """#2853: the column lane's isothermal rest start is announced too (it
    returns before the gridpoint branches that warn)."""
    import logging
    with caplog.at_level(logging.WARNING, logger="legoesm.driver"):
        _driver(tmp_path, T_init=250.0)
    hit = [r.getMessage() for r in caplog.records
           if r.getMessage().startswith("ic='default':")]
    assert len(hit) == 1 and "isothermal at 250.0 K" in hit[0], hit


def test_dry_heating_moves_the_exner_perturbation_memory(tmp_path):
    """Physics heating and a driver T edit move ``exner_pr`` with ``exner``
    (icon4py update_exner_theta_v_and_perturbed_exner): ``exner - exner_pr``
    (the reference profile) is unchanged, so the next predictor does not read
    the physics increment as dynamics."""
    from legoesm.core.state import HydrostaticTendencies
    drv = _driver(tmp_path)
    col, nat = drv.model, drv.state.native
    shp = nat.rho.shape
    heat = jnp.zeros(shp).at[5, 3].set(1e-4)
    tend = HydrostaticTendencies(du_dt=None, dv_dt=None, dp_s_dt=None, dphis_dt=None,
                                 dT_dt=heat)
    view = col.column_view(nat)
    edited = col.to_bundle(view._replace(T=view.T.replace(data=view.T.data + heat)))
    for new in (col.apply_tendencies(nat, tend, DT), edited):
        assert np.asarray(new.exner)[5, 3] != np.asarray(nat.exner)[5, 3]
        np.testing.assert_allclose(np.asarray(new.exner - new.exner_pr),
                                   np.asarray(nat.exner - nat.exner_pr), rtol=0, atol=1e-15)


@pytest.mark.parametrize("moist", [False, True])
def test_heating_gradient_survives_a_zero_increment(tmp_path, moist):
    """d(T_v)/d(heating) at ZERO heating equals its finite difference, on an
    EVOLVED state (its own EOS residual), for the physics increment (moist)
    and the driver's T write-back (dry and moist): no ``edit != 0`` switch may
    cut the gradient or jump where the edit vanishes."""
    from legoesm.core.state import HydrostaticTendencies
    drv = _driver(tmp_path, **({"microphysics": "kessler", "rh_init": 0.5} if moist else {}))
    col, nat = drv.model, drv.state.native
    for _ in range(3):
        nat = col.dyn.step(nat, DT)
    shp = nat.rho.shape
    prof = jnp.zeros(shp).at[4, 2].set(1.0)
    view = col.column_view(nat)

    def tv(st):
        return jnp.sum(st.theta_v * st.exner * prof)

    def edit_state(s):
        return col.to_bundle(view._replace(T=view.T.replace(data=view.T.data + s * prof)))

    def phys_state(s):
        tend = HydrostaticTendencies(du_dt=None, dv_dt=None, dp_s_dt=None,
                                     dphis_dt=None, dT_dt=s * 1e-5 * prof,
                                     tracer_tendencies={})
        return col.apply_tendencies(nat, tend, DT)
    states = [edit_state] + ([phys_state] if moist else [])
    for st_of in states:
        # zero edit: every native field bitwise, jitted (XLA fusion included)
        same = jax.jit(st_of)(0.0)
        for k in ("rho", "exner", "theta_v", "exner_pr", "tracers"):
            if getattr(nat, k) is not None:
                np.testing.assert_array_equal(np.asarray(getattr(same, k)),
                                              np.asarray(getattr(nat, k)), err_msg=k)
    for f in [lambda s, st_of=st_of: tv(st_of(s)) for st_of in states]:
        g = float(jax.grad(f)(0.0))
        h = 1e-3
        fd = float((f(h) - f(-h)) / (2 * h))
        assert fd != 0.0
        np.testing.assert_allclose(g, fd, rtol=1e-6)
        # zero edit: the identity, bitwise, eager and jitted
        assert float(f(0.0)) == float(tv(nat))
        assert float(jax.jit(f)(0.0)) == float(tv(nat))


def test_moist_heat_is_exact_on_an_evolved_state(tmp_path):
    """After dynamics the native state carries an equation-of-state residual;
    a heated cell still gains exactly ``c_p dT dt / c_v,moist`` and a driver
    T edit is realized exactly (edited cells take the EOS values, not an
    increment of the evolved ones)."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import cv_moist, tv_factor
    from legoesm.core.state import HydrostaticTendencies
    drv = _driver(tmp_path, microphysics="kessler")
    col, nat = drv.model, drv.state.native
    for _ in range(3):
        nat = col.dyn.step(nat, DT)
    shp = nat.rho.shape
    names = col.tracer_names
    T0 = nat.theta_v * nat.exner / tv_factor(nat.tracers, names)
    heat = jnp.zeros(shp).at[4, 2].set(1e-4)
    tend = HydrostaticTendencies(du_dt=None, dv_dt=None, dp_s_dt=None, dphis_dt=None,
                                 dT_dt=heat, tracer_tendencies={})
    new = col.apply_tendencies(nat, tend, DT)
    T1 = new.theta_v * new.exner / tv_factor(new.tracers, names)
    want = constants.c_pd * 1e-4 * DT / cv_moist(nat.tracers, names)[4, 2]
    np.testing.assert_allclose(float(T1[4, 2] - T0[4, 2]), float(want), rtol=1e-12)
    view = col.column_view(nat)
    Te = view.T.data.at[4, 2].add(1.5)
    ed = col.to_bundle(view._replace(T=view.T.replace(data=Te)))
    np.testing.assert_allclose(np.asarray(col.column_view(ed).T.data)[4, 2],
                               float(Te[4, 2]), rtol=1e-14)


def test_moist_view_water_edit_moves_total_density(tmp_path):
    """A driver post-step water edit through the column view (rain removed
    from one cell) leaves the air with its mass: dry mass exact, total mass
    down by exactly the removed water; unedited cells bitwise."""
    drv = _driver(tmp_path, microphysics="kessler")
    col = drv.model
    nat = drv.state.native
    nat = nat._replace(tracers=nat.tracers.at[:, :, 2].set(1e-4))
    view = col.column_view(nat)
    q_r = view.tracers["q_r"].data.at[7, 3].set(0.0)
    edited = view._replace(tracers={**view.tracers, "q_r": view.tracers["q_r"].replace(data=q_r)})
    new = col.to_bundle(edited)
    dm0, dry0 = _masses(col, nat)
    dm1, dry1 = _masses(col, new)
    np.testing.assert_allclose(dry1, dry0, rtol=1e-14)
    np.testing.assert_allclose(dm0[7, 3] - dm1[7, 3], dm0[7, 3] * 1e-4, rtol=1e-10)
    mask = np.ones(nat.rho.shape, bool)
    mask[7, 3] = False
    for k in ("rho", "exner", "theta_v"):
        np.testing.assert_array_equal(np.asarray(getattr(new, k))[mask],
                                      np.asarray(getattr(nat, k))[mask])


def test_passive_tracers_keep_the_dry_thermodynamics(tmp_path):
    """A column model built with a passive tracer list on a dry run stays on
    the dry path (moist thermodynamics are selected by the run's physics,
    not by the tracer list)."""
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import ICONColumnModel
    drv = _driver(tmp_path)
    col = ICONColumnModel(drv.model.dyn, drv.model.sigma_coord, drv.model.mesh,
                          tracer_names=("passive",))
    assert not col.moist
    col.init_state(drv)                    # the dry run's physics
    assert not col.moist
    st = drv.state
    np.testing.assert_array_equal(np.asarray(st.T.data),
                                  np.asarray(st.native.theta_v * st.native.exner))


@pytest.mark.parametrize("turbulence", ["none", "icon_tmx"])
def test_moist_driver_run_keeps_dry_mass_and_restarts_bitwise(tmp_path, turbulence):
    """Kessler + gray radiation, 2 days straight vs 1 + checkpoint + 1:
    dry air mass exact to round-off over the run (water comes and goes with
    the surface fluxes and rain), native state and tracers bitwise."""
    runs = {}
    for name, days in (("c", 2.0), ("a", 1.0)):
        d = tmp_path / name
        d.mkdir()
        drv = _driver(d, days=days, checkpoint_days=1, microphysics="kessler", turbulence=turbulence)
        dm0, dry0 = _masses(drv.model, drv.state.native)
        assert drv.run() == "COMPLETED"
        runs[name] = drv
        if name == "c":
            dm1, dry1 = _masses(drv.model, drv.state.native)
            assert abs(dry1.sum() / dry0.sum() - 1.0) < 1e-13
            # the public diagnostic is the DRY mass (water taken out), codex
            # 2026-12-13: precipitation must not read as dry-air loss
            np.testing.assert_allclose(float(drv.model.compute_dry_mass(drv.state)),
                                       dry1.sum(), rtol=1e-13)
            assert abs(dm1.sum() / dm0.sum() - 1.0) > 1e-9      # water moved mass
    b = tmp_path / "b"
    b.mkdir()
    drv_b = _driver(b, days=1.0, checkpoint_days=1, microphysics="kessler", turbulence=turbulence)
    step, day = drv_b.load_checkpoint(tmp_path / "a" / "checkpoint_day_0001.npz")
    assert drv_b.run(start_step=step, start_day=day) == "COMPLETED"
    nc, nb = runs["c"].state.native, drv_b.state.native
    for k in ("vn", "w", "rho", "exner", "theta_v", "exner_pr", "ddt_w_adv",
              "initial", "tracers", "marchuk_even"):
        np.testing.assert_array_equal(np.asarray(getattr(nb, k)),
                                      np.asarray(getattr(nc, k)), err_msg=k)


# --------------------------------------------------------------------------- #
# sedimentation fluxes: momentum and energy carried by falling water
# --------------------------------------------------------------------------- #

def _kessler_case(tmp_path, drop_face=None):
    """A rainy, sheared moist column state; Kessler on ICON's own rho / dz
    (the lane's coordinate); the lane's increments with the reported fluxes.
    ``drop_face``: planted violation, zero the flux at that half level."""
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_microphysics
    from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
    from legoesm.core.state import HydrostaticTendencies
    drv = _driver(tmp_path, microphysics="kessler")
    col, nat = drv.model, drv.state.native
    g = col.grid
    lat = np.asarray(g.cell_lat)[:, None]
    zf = np.asarray(col.dyn.metrics.z_mc)
    qr = 2e-3 * np.exp(-((zf - 3000.0) / 1500.0) ** 2) * (0.5 + 0.5 * np.cos(lat))
    qc = 5e-4 * np.exp(-((zf - 2000.0) / 1000.0) ** 2)
    nat = nat._replace(tracers=nat.tracers.at[:, :, 2].set(qr).at[:, :, 1].set(qc),
                       vn=nat.vn + jnp.asarray(1e-3 * np.asarray(col.dyn.metrics.z_mc)
                                                .mean(axis=0))[None, :]
                       * g.primal_normal_v1[:, None],          # sheared westerly
                       # vertically varying w: its KE moves with the water too
                       w=jnp.asarray(0.5 * np.sin(np.pi * np.asarray(col.dyn.metrics.z_ifc)
                                                  / 4000.0) * (0.5 + 0.5 * np.cos(lat))))
    view = col.column_view(nat)
    coord = col.pressure_coord(nat)
    rho, dz = coord.column_rho_dz
    z = jnp.zeros_like(view.T.data)
    hm = HydrometeorState(q_c=view.tracers["q_c"].data, q_r=view.tracers["q_r"].data,
                          q_i=z, q_s=z, q_g=z, N_c=z, N_r=z, N_i=z)
    out = kessler_microphysics(view.T.data, view.tracers["q_v"].data, hm,
                               coord.pressure_at_full(view.p_s.data),
                               coord.pressure_at_half(view.p_s.data), rho, dz, DT,
                               KesslerConfig())
    sed = out.sed_flux_half
    if drop_face is not None:
        sed = sed.at[:, drop_face, :].set(0.0)
    tend = HydrostaticTendencies(
        du_dt=None, dv_dt=None, dT_dt=out.dT_dt, dp_s_dt=None, dphis_dt=None,
        tracer_tendencies={"q_v": out.dq_v_dt, "q_c": out.dq_c_dt, "q_r": out.dq_r_dt},
        sed_flux_half=sed)
    new, led = col.apply_with_sedimentation(
        nat, None, None, tend.dT_dt, sed, tend.tracer_tendencies, DT,
        lambda x: None if x is None else jnp.asarray(getattr(x, "data", x)))
    return col, nat, new, led, out


def _edge_momentum_closure(led, new):
    """Per edge column: sum m1_e vn' - sum m0_e vn_mid == sinks - precip export."""
    m0e, m1e = (np.asarray(x) for x in led["m_edge"])
    lhs = (m1e * np.asarray(new.vn)).sum(1) - (m0e * np.asarray(led["vn_mid"])).sum(1)
    rhs = (np.asarray(led["sink_edge_momentum"]).sum(1)
           - np.asarray(led["precip_edge_momentum"]))
    # per edge column, relative to that column's own momentum magnitude
    scale = (m0e * np.abs(np.asarray(led["vn_mid"]))).sum(1)
    assert np.isfinite(lhs).all() and np.isfinite(rhs).all()
    calm = scale == 0.0
    assert (lhs[calm] == rhs[calm]).all()
    sc = np.where(calm, 1.0, scale)
    return (np.abs(lhs - rhs) / sc).max(), (np.abs(rhs) / sc).max()


def _energy_residual(col, nat, new, led):
    """Per column: E(new) - E(old) - (phase + sources - precipitation), with
    E = m (c_vd T + L_v q_v + g z + K) of the REALIZED native states."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.icon_nh import (cell_kinetic_energy_h,
                                                         cell_kinetic_energy_w)
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import tv_factor
    cvd, L, g = constants.c_vd, constants.L_v, constants.g
    z = np.asarray(col.dyn.metrics.z_mc)
    dz = np.asarray(col.dyn.metrics.ddqz_z_full)
    iv = col.tracer_names.index("q_v")

    def E(st, K):
        m = np.asarray(st.rho) * dz
        T = np.asarray(st.theta_v * st.exner / tv_factor(st.tracers, col.tracer_names))
        return (m * (cvd * T + L * np.asarray(st.tracers[:, :, iv]) + g * z + K)).sum(1)
    E0 = E(nat, np.asarray(led["K"][0]))          # after the other physics' wind work
    E1 = E(new, np.asarray(cell_kinetic_energy_h(new.vn, col.grid)
                           + cell_kinetic_energy_w(new.w)))
    pe = np.abs(np.asarray(led["precip_energy"]))
    resid = E1 - E0 - (np.asarray(led["phase_energy"]).sum(1)
                       + np.asarray(led["source_energy"]).sum(1) - pe)
    # per column: round-off of that column's energy plus 1e-9 of its own export
    bad = ~(np.abs(resid) <= 1e-13 * np.abs(E0) + 1e-9 * pe)     # NaN counts as bad
    return int(bad.sum()), pe.max()


def test_sedimentation_moves_momentum_and_energy_and_closes(tmp_path):
    """Kessler with reported fluxes, rainy sheared column: momentum of the
    prognostic edge winds closes per edge column (only the precipitation
    exports it), the total energy of the REALIZED state closes per column
    against the phase / source terms and the precipitation's energy, the
    flux divergence is the rain's mass change (no spurious source) and the
    bottom flux is the surface precipitation."""
    from legoesm import constants
    col, nat, new, led, out = _kessler_case(tmp_path)
    P = np.asarray(out.sed_flux_half[:, :, 2])
    assert P[:, -1].max() > 1e-5                                    # it rains
    np.testing.assert_allclose(P[:, -1], np.asarray(out.precipitation), rtol=1e-12)
    assert np.abs(np.asarray(led["S"])).max() < 1e-10 * DT * np.abs(P).max()
    err, exported = _edge_momentum_closure(led, new)
    assert exported > 1e-8 and err < 1e-14, (err, exported)
    nbad, pe = _energy_residual(col, nat, new, led)
    assert pe > 1.0 and nbad == 0, nbad
    # Kessler's latent heating cancels its vapour change (simplified thermodynamics)
    assert np.abs(np.asarray(led["phase_energy"]).sum(1)).max() < 1e-9 * pe
    np.testing.assert_allclose(np.asarray(new.rho * col.dyn.metrics.ddqz_z_full),
                               np.asarray(led["m"]), rtol=1e-14)
    # realized cell momentum (reconstructed from the edges): reported only
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import cell_wind
    area = np.asarray(col.grid.cell_area)[:, None]
    m0, m1 = area * np.asarray(led["pre"]["m"]), area * np.asarray(led["m"])
    u0 = np.asarray(cell_wind(led["vn_mid"], col.grid)[0])
    u1 = np.asarray(cell_wind(new.vn, col.grid)[0])
    print("cell-reconstructed zonal momentum change (global, area-weighted):",
          (m1 * u1).sum() - (m0 * u0).sum(), "of", (m0 * np.abs(u0)).sum(),
          "; c_vd sanity", constants.c_vd)


def test_sedimentation_through_flow_beyond_a_layer_mass_stays_bounded(tmp_path):
    """Through-flow of more than a layer's mass in one step: rain from a
    massive upper reservoir layer falls through the thin lower layers.  With
    the implicit donor every new edge wind is a convex combination of the old
    ones (within their range per edge column), each layer's transported
    temperature is no colder than the mass-weighted mixture of its old air
    and the arriving water, rain stays non-negative, and momentum and
    energy close."""
    drv = _driver(tmp_path, microphysics="kessler")
    col, nat = drv.model, drv.state.native
    m0 = np.asarray(nat.rho * col.dyn.metrics.ddqz_z_full)
    nC, nlev = m0.shape
    res = int(np.argmax(m0[0, :nlev - 2]))                 # reservoir layer
    flux = 0.8 * m0[:, res] / DT
    assert (flux[:, None] * DT > m0[:, res + 1:]).any()     # > a layer's mass
    sed = jnp.zeros((nC, nlev + 1, 6)).at[:, res + 1:, 2].set(jnp.asarray(flux)[:, None])
    q = nat.tracers.at[:, res, 2].set(0.85)
    sign = jnp.asarray(np.where(np.arange(nlev) % 2 == 0, 1.0, -1.0))
    nat = nat._replace(tracers=q, vn=nat.vn + 10.0 * sign[None, :]
                       * col.grid.primal_normal_v1[:, None])
    dq_r = jnp.asarray(-np.diff(np.asarray(sed[:, :, 2]), axis=1) / m0)
    new, led = col.apply_with_sedimentation(
        nat, None, None, None, sed, {"q_r": dq_r}, DT,
        lambda x: None if x is None else jnp.asarray(getattr(x, "data", x)))
    assert (np.asarray(new.tracers[:, :, 2]) >= 0.0).all()
    v0, v1 = np.asarray(led["vn_mid"]), np.asarray(new.vn)
    lo, hi = v0.min(axis=1, keepdims=True), v0.max(axis=1, keepdims=True)
    assert (v1 >= lo - 1e-12).all() and (v1 <= hi + 1e-12).all()
    err, _ = _edge_momentum_closure(led, new)
    assert err < 1e-14, err
    # transported temperature vs the mixture (same stage on both sides)
    m0p, T0 = np.asarray(led["pre"]["m"]), np.asarray(led["pre"]["T"])
    T_tr = np.asarray(led["T_transport"])
    F_in = DT * np.asarray(sed[:, :-1, 2])
    T_above = np.concatenate([np.zeros_like(T_tr[:, :1]), T_tr[:, :-1]], axis=1)
    T_mix = (m0p * T0 + F_in * T_above) / (m0p + F_in)
    assert (T_tr - T_mix >= -1e-9).all(), (T_tr - T_mix).min()
    nbad, pe = _energy_residual(col, nat, new, led)
    assert nbad == 0, nbad
    # the realized-KE heat (edge vs cell mixing mismatch) stays small: on the
    # flat-terrain lane neighbouring cells share dz, so edge and cell masses
    # differ only by the horizontal density contrast
    dT_k = np.asarray(led["T"]) - T_tr
    print("KE heat [K] at 0.8 reservoir-mass through-flow, +-10 m/s shear: min",
          dT_k.min(), "max", dT_k.max())
    assert dT_k.min() > -1e-3 and dT_k.max() < 0.5, (dT_k.min(), dT_k.max())


def test_rainy_next_to_dry_columns_keeps_the_ke_heat_bounded(tmp_path):
    """Horizontal flux contrast: rain falls through the northern-hemisphere
    columns only (0.8 of the reservoir layer's mass through thinner layers),
    +-10 m/s alternating layers.  Dry neighbours gain reconstructed kinetic
    energy from the shared edges; the resulting cooling is bounded (measured
    and asserted), energy and momentum close."""
    drv = _driver(tmp_path, microphysics="kessler")
    col, nat = drv.model, drv.state.native
    m0 = np.asarray(nat.rho * col.dyn.metrics.ddqz_z_full)
    nC, nlev = m0.shape
    res = int(np.argmax(m0[0, :nlev - 2]))
    wet = (np.asarray(col.grid.cell_lat) > 0.0)[:, None]
    flux = np.where(wet, 0.8 * m0[:, res:res + 1] / DT, 0.0)
    sed = jnp.zeros((nC, nlev + 1, 6)).at[:, res + 1:, 2].set(jnp.asarray(flux))
    q = nat.tracers.at[:, res, 2].set(jnp.where(jnp.asarray(wet[:, 0]), 0.85, 0.0))
    sign = jnp.asarray(np.where(np.arange(nlev) % 2 == 0, 1.0, -1.0))
    nat = nat._replace(tracers=q, vn=nat.vn + 10.0 * sign[None, :]
                       * col.grid.primal_normal_v1[:, None])
    dq_r = jnp.asarray(-np.diff(np.asarray(sed[:, :, 2]), axis=1) / m0)
    new, led = col.apply_with_sedimentation(
        nat, None, None, None, sed, {"q_r": dq_r}, DT,
        lambda x: None if x is None else jnp.asarray(getattr(x, "data", x)))
    err, _ = _edge_momentum_closure(led, new)
    assert err < 1e-14, err
    nbad, _ = _energy_residual(col, nat, new, led)
    assert nbad == 0, nbad
    dT_k = np.asarray(led["T"]) - np.asarray(led["T_transport"])
    dry = ~wet[:, 0]
    print("KE heat [K], dry columns: min", dT_k[dry].min(), "; wet: min",
          dT_k[~dry].min(), "max", dT_k[~dry].max())
    # stated limit (measured 2026-12-01: -3.7e-5 K): the realized-wind KE a
    # dry neighbour gains through a shared edge cools it by < 1e-3 K even at
    # this extreme through-flow
    assert dT_k.min() > -1e-3, dT_k.min()
    assert np.isfinite(np.asarray(new.theta_v)).all()


@pytest.mark.parametrize("variant", ["escomp", "icon"])
def test_rainy_driver_step_reaches_the_sedimentation_coupling(tmp_path, variant):
    """Production path: a rainy moist driver state stepped through the
    driver's physics; the Kessler face fluxes arrive at the lane's
    sedimentation coupling (non-zero, through combined physics)."""
    drv = _driver(tmp_path, microphysics="kessler", kessler_variant=variant, days=2 * DT / 86400.0)
    col = drv.model
    seen = []
    orig = col.apply_with_sedimentation

    def spy(nat, du, dv, dT, sed, tt, dt, d):
        jax.debug.callback(lambda x: seen.append(float(x)), jnp.max(sed))
        return orig(nat, du, dv, dT, sed, tt, dt, d)
    col.apply_with_sedimentation = spy
    view = drv.state
    zf = np.asarray(col.dyn.metrics.z_mc)
    q_r = view.tracers["q_r"].data + jnp.asarray(2e-3 * np.exp(-((zf - 2000.0) / 800.0) ** 2))
    drv.state = view._replace(tracers={**view.tracers,
                                       "q_r": view.tracers["q_r"].replace(data=q_r)})
    assert drv.run() == "COMPLETED"
    assert seen and max(seen) > 1e-5, seen


@pytest.mark.parametrize("scheme", ["icon_cloudice", "icon_cloudice2mom"])
def test_icon_nh_refuses_cloudice_without_sedimentation_flux(tmp_path, scheme):
    with pytest.raises((ValueError, NotImplementedError), match="sedimentation flux"):
        _driver(tmp_path, microphysics=scheme)


@pytest.mark.parametrize("selection", [
    dict(microphysics="seifert_beheng", seifert_beheng_variant="icon_2mom"),
    dict(microphysics="seifert_beheng", seifert_beheng_variant="icon_2mom",
         icon_2mom_lprogmelt=True),
    dict(microphysics="icon_cloudice2mom"),
])
def test_icon_nh_refuses_bottom_only_sedimentation_fluxes(tmp_path, selection):
    with pytest.raises(ValueError, match="only bottom fluxes.*per-interface sedimentation fluxes"):
        _driver(tmp_path, **selection)


def test_dropped_sedimentation_flux_is_caught(tmp_path):
    """Planted violation: zero the reported flux at one interior half level;
    the flux divergence no longer matches the rain's mass change, so the
    non-falling source S (which carries no momentum) becomes the size of the
    dropped flux."""
    col, nat, new, led, out = _kessler_case(tmp_path, drop_face=NLEV // 2)
    P = np.asarray(out.sed_flux_half[:, NLEV // 2, 2])
    assert P.max() > 1e-6
    assert np.abs(np.asarray(led["S"])).max() > 0.5 * DT * P.max()


def test_moist_lane_buoyancy_uses_the_shared_density_temperature(monkeypatch):
    """Reuse rule (#2756): the ICON lane's virtual-temperature factor is the
    shared ``moist_density_temperature`` (thermo.density_temperature), not a
    private copy -- equal to it, and it follows the shared symbol."""
    from legoesm.atmosphere.dynamics.gcm import icon_nh_column as icol
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as peg
    from legoesm.thermo import density_temperature
    names = ("q_v", "q_c", "q_r", "foo")
    rng = np.random.default_rng(1)
    tr_ = jnp.asarray(rng.uniform(0, 0.02, (5, 4, 4)))
    want = density_temperature(jnp.ones((5, 4)), tr_[:, :, 0], tr_[:, :, 1] + tr_[:, :, 2])
    np.testing.assert_allclose(np.asarray(icol.tv_factor(tr_, names)), np.asarray(want),
                               rtol=1e-15)
    seen = []
    real = peg.moist_density_temperature
    monkeypatch.setattr(peg, "moist_density_temperature",
                        lambda T, d, *a, **k: seen.append(sorted(d)) or real(T, d, *a, **k))
    icol.tv_factor(tr_, names)
    assert seen and "q_v" in seen[0]


def test_icon_tmx_step_applies_the_published_surface_fluxes(tmp_path, monkeypatch):
    """One windy driver step against the same step with the handed fluxes set to zero: dry air is
    kept, the water gained is the published evaporation minus the rain, the lowest wind slows and
    the lowest air warms where the published heat flux is upward."""
    from legoesm.atmosphere.dynamics.gcm import icon_nh_tmx
    orig, new, water, flux = icon_nh_tmx.tmx_step, {}, {}, {}
    for name, factor in (("on", 1.0), ("zero", 0.0)):
        monkeypatch.setattr(icon_nh_tmx, "tmx_step", lambda *a, surface, factor=factor, **k: orig(
            *a, surface=jax.tree.map(lambda x: factor * x, surface), **k))
        (tmp_path / name).mkdir()
        drv = _driver(tmp_path / name, microphysics="kessler", turbulence="icon_tmx", days=DT / 86400.0)
        col, g = drv.model, drv.model.grid
        nat = drv.state.native
        east = np.cross([0.0, 0.0, 10.0], np.asarray(g.edge_xyz))       # 10 m/s solid rotation
        nat = nat._replace(vn=nat.vn + jnp.sum(g.primal_normal_xyz * east, axis=1)[:, None])
        drv.state = col._view(nat)
        dm0, dry0 = _masses(col, nat)
        assert drv.run() == "COMPLETED"
        new[name] = drv.state
        dm1, dry1 = _masses(col, drv.state.native)
        assert abs(dry1.sum() / dry0.sum() - 1.0) < 1e-13
        d = dict(zip(("precip", *MPAS_SFC_DIAG_EXTRA_KEYS), col._sfc_diag[2:]))
        flux[name] = {k: np.asarray(getattr(d[k], "data", d[k])) for k in ("precip", "evap_sfc", "shflx_sfc")}
        water[name] = float(dm1.sum() - dm0.sum())
    on, area = flux["on"], np.asarray(g.cell_area)
    np.testing.assert_allclose(water["on"], DT * float((area * (on["evap_sfc"] - on["precip"])).sum()), rtol=1e-6)
    assert water["on"] > 100.0 * abs(water["zero"])
    ke = {k: float((np.asarray(n.native.vn[:, -1]) ** 2).mean()) for k, n in new.items()}
    assert ke["on"] < 0.95 * ke["zero"], ke
    warming = np.asarray(new["on"].T.data - new["zero"].T.data)[:, -1]
    strong = np.abs(on["shflx_sfc"]) > 5.0
    assert strong.sum() > 0.5 * strong.size and (warming[strong] * on["shflx_sfc"][strong] > 0).all()


@pytest.mark.parametrize("lane", [dict(), dict(discretization="icon", model_type="nonhydrostatic")])
def test_icon_tmx_needs_the_icon_column_lane(lane):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig
    assert ExperimentConfig().turbulence != "icon_tmx" and not ExperimentConfig().icon_tmx_exact
    with pytest.raises(ValueError, match="icon_tmx"):
        ExperimentConfig(turbulence="icon_tmx", dycore=DycoreConfig(**lane)).validate_strict()


def test_icon_tmx_surface_exchange_uses_one_column_with_and_without_land(tmp_path):
    """Handing over land fluxes leaves the ocean cells' own exchange unchanged, and the land cells
    get exactly the land's fluxes. The boundary-layer height does not include the terrain height."""
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    from legoesm.atmosphere.physics.turbulence.integration import _make_mpas_turbulence
    drv = _driver(tmp_path, microphysics="kessler", turbulence="icon_tmx", topography="gaussian")
    col, g = drv.model, drv.model.grid
    nat = drv.state.native
    east = np.cross([0.0, 0.0, 10.0], np.asarray(g.edge_xyz))
    nat = nat._replace(vn=nat.vn + jnp.sum(g.primal_normal_xyz * east, axis=1)[:, None])
    view, n = col._view(nat), g.n_cells
    land = np.arange(n) % 2 == 0
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="icon_tmx"), DT, f_land=jnp.asarray(land, jnp.float64))
    keys = ("shflx_sfc", "lhflx_sfc", "evap_sfc", "taux_sfc", "tauy_sfc")
    given = dict(shflx_land=jnp.full(n, 40.0), lhflx_land=jnp.full(n, 90.0), evap_land=jnp.full(n, 3.0e-5))

    def fluxes(**extra):
        tend, updates = fn(view, col.mesh, col.pressure_coord(nat),
                           forcing={"T_sfc": view.T.data[:, -1] + 3.0, **extra})
        return {k: np.asarray(getattr(tend, k).data) for k in keys}, np.asarray(updates["pblh"])
    (ocean, pblh), (both, _) = fluxes(), fluxes(**given)
    for k in keys:
        assert np.abs(ocean[k][~land]).max() > 0.0
        np.testing.assert_allclose(both[k][~land], ocean[k][~land], rtol=1e-12, err_msg=k)
    for k, v in zip(keys, (40.0, 90.0, 3.0e-5)):
        np.testing.assert_allclose(both[k][land], v, rtol=1e-12, err_msg=k)
    z_s = np.asarray(col.dyn.metrics.topography)
    assert z_s.max() > 1000.0 and pblh[z_s.argmax()] < z_s.max(), (pblh[z_s.argmax()], z_s.max())
