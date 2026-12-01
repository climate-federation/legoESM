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

RES, NLEV, DT = 2, 8, 1800.0


def _cfg(out, **over):
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
    dycore = DycoreConfig(model_type="nonhydrostatic", discretization="icon", dt=DT,
                          column_lane=over.pop("column", True), fix_mass=False,
                          energy_fixer=False)
    base = dict(grid=GridConfig(grid_type="mpas", resolution=RES, nlev=NLEV),
                dycore=dycore, days=over.pop("days", 3 * DT / 86400.0),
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
    th, ex = add_heat_at_fixed_density(nat.theta_v, nat.exner,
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
    (dict(microphysics="morrison"), "specific"),
    (dict(topography="gaussian"), "topography"),
    (dict(column=False), "column_lane=True"),
])
def test_refusals(tmp_path, over, frag):
    from legoesm.driver.model_driver import ModelDriver
    drv = ModelDriver(_cfg(tmp_path, **over), output_dir=tmp_path)
    with pytest.raises((ValueError, NotImplementedError), match=frag):
        drv.setup()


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
    for k in ("vn", "w", "rho", "exner", "theta_v", "exner_pr", "ddt_w_adv"):
        np.testing.assert_array_equal(np.asarray(getattr(nb, k)),
                                      np.asarray(getattr(nc, k)), err_msg=k)
    # a foreign (non-ICON) checkpoint is refused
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


# --------------------------------------------------------------------------- #
# moist lane
# --------------------------------------------------------------------------- #

def _masses(col, nat):
    g, m = col.grid, col.dyn.metrics
    dm = np.asarray(g.cell_area[:, None] * m.ddqz_z_full * nat.rho)
    idx = [i for i, nm in enumerate(col.tracer_names) if nm.startswith("q_")]
    qt = np.asarray(nat.tracers)[:, :, idx].sum(axis=2)
    return dm, dm * (1.0 - qt)


def test_moist_water_mass_increment_closes_to_round_off(tmp_path):
    """Synthetic physics: rain falls out of a layer (dq_r < 0), vapour
    condenses (dq_v < 0, dq_c > 0).  Each tracer's mass changes by exactly
    rho dz dt dq, the total mass by the water change only (precipitation
    leaves the air), the dry mass not at all; T_v from the new T and q is
    the EOS value at the new density.  Planted violation: the same increment
    applied at fixed density (q += dt dq) changes the dry mass."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import tv_factor
    from legoesm.core.state import HydrostaticTendencies
    drv = _driver(tmp_path, microphysics="kessler")
    col, nat = drv.model, drv.state.native
    assert col.moist and col.tracer_names == ("q_v", "q_c", "q_r")
    nat = nat._replace(tracers=nat.tracers.at[:, :, 2].set(1e-4).at[:, :, 1].set(2e-4))
    shp = nat.rho.shape
    tt = {"q_v": jnp.full(shp, -1e-8), "q_c": jnp.full(shp, 1e-8),
          "q_r": jnp.full(shp, -5e-8), "q_i": jnp.full(shp, 3e-8)}   # q_i not carried
    tend = HydrostaticTendencies(du_dt=None, dv_dt=None, dT_dt=jnp.full(shp, 1e-5),
                                 dp_s_dt=None, dphis_dt=None, tracer_tendencies=tt)
    new = col.apply_tendencies(nat, tend, DT)
    dm0, dry0 = _masses(col, nat)
    dm1, dry1 = _masses(col, new)
    np.testing.assert_allclose(dry1, dry0, rtol=1e-14)
    dz_a = np.asarray(col.grid.cell_area[:, None] * col.dyn.metrics.ddqz_z_full)
    for i, nm in enumerate(col.tracer_names):
        np.testing.assert_allclose(
            dz_a * np.asarray(new.rho * new.tracers[:, :, i]),
            dz_a * np.asarray(nat.rho * (nat.tracers[:, :, i] + DT * tt[nm])),
            rtol=1e-13, atol=1e-20, err_msg=nm)
    water = DT * (-1e-8 + 1e-8 - 5e-8)
    np.testing.assert_allclose(dm1.sum() - dm0.sum(), water * dm0.sum(), rtol=1e-9)
    Tv = np.asarray(new.theta_v * new.exner)
    np.testing.assert_allclose(Tv, constants.p_ref / constants.R_d * np.asarray(
        new.exner ** (constants.c_pd / constants.R_d) / new.rho), rtol=1e-13)
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import cv_moist
    T0 = np.asarray(nat.theta_v * nat.exner / tv_factor(nat.tracers, col.tracer_names))
    T1 = Tv / np.asarray(tv_factor(new.tracers, col.tracer_names))
    np.testing.assert_allclose(T1 - T0, constants.c_pd * 1e-5 * DT
                               / np.asarray(cv_moist(nat.tracers, col.tracer_names)),
                               rtol=1e-8)
    # a zero increment leaves the native state bitwise
    zero = HydrostaticTendencies(du_dt=None, dv_dt=None, dT_dt=jnp.zeros(shp),
                                 dp_s_dt=None, dphis_dt=None,
                                 tracer_tendencies={"q_i": jnp.full(shp, 1e-6)})
    same = col.apply_tendencies(nat, zero, DT)
    for k in ("rho", "exner", "theta_v", "exner_pr", "tracers"):
        np.testing.assert_array_equal(np.asarray(getattr(same, k)).view(np.int64),
                                      np.asarray(getattr(nat, k)).view(np.int64))
    # mixed: one heated cell; every other cell bit-identical (signed zeros too)
    one = HydrostaticTendencies(du_dt=None, dv_dt=None,
                                dT_dt=jnp.zeros(shp).at[3, 4].set(1e-5),
                                dp_s_dt=None, dphis_dt=None, tracer_tendencies={})
    mixed = col.apply_tendencies(nat, one, DT)
    mask = np.ones(shp, bool)
    mask[3, 4] = False
    for k in ("rho", "exner", "theta_v", "exner_pr"):
        a_, b_ = np.asarray(getattr(mixed, k)), np.asarray(getattr(nat, k))
        np.testing.assert_array_equal(a_[mask].view(np.int64), b_[mask].view(np.int64))
    assert np.asarray(mixed.exner)[3, 4] != np.asarray(nat.exner)[3, 4]
    # planted violation: fixed-density update creates/destroys dry air
    bad = nat._replace(tracers=nat.tracers + DT * jnp.stack(
        [tt[nm] for nm in col.tracer_names], axis=2))
    assert np.abs(_masses(col, bad)[1].sum() / dry0.sum() - 1) > 1e-9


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


def test_moist_driver_run_keeps_dry_mass_and_restarts_bitwise(tmp_path):
    """Kessler + gray radiation, 2 days straight vs 1 + checkpoint + 1:
    dry air mass exact to round-off over the run (water comes and goes with
    the surface fluxes and rain), native state and tracers bitwise."""
    runs = {}
    for name, days in (("c", 2.0), ("a", 1.0)):
        d = tmp_path / name
        d.mkdir()
        drv = _driver(d, days=days, checkpoint_days=1, microphysics="kessler")
        dm0, dry0 = _masses(drv.model, drv.state.native)
        assert drv.run() == "COMPLETED"
        runs[name] = drv
        if name == "c":
            dm1, dry1 = _masses(drv.model, drv.state.native)
            assert abs(dry1.sum() / dry0.sum() - 1.0) < 1e-13
            assert abs(dm1.sum() / dm0.sum() - 1.0) > 1e-9      # water moved mass
    b = tmp_path / "b"
    b.mkdir()
    drv_b = _driver(b, days=1.0, checkpoint_days=1, microphysics="kessler")
    step, day = drv_b.load_checkpoint(tmp_path / "a" / "checkpoint_day_0001.npz")
    assert drv_b.run(start_step=step, start_day=day) == "COMPLETED"
    nc, nb = runs["c"].state.native, drv_b.state.native
    for k in ("vn", "w", "rho", "exner", "theta_v", "exner_pr", "tracers"):
        np.testing.assert_array_equal(np.asarray(getattr(nb, k)),
                                      np.asarray(getattr(nc, k)), err_msg=k)
