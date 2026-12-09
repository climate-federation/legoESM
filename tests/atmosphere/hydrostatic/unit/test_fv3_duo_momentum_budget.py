"""Momentum-budget diagnostic on the FV3 duo column lane (default OFF).

Pins: (1) the dycore's hydrostatic omega fill and pre-remap winds leave
every prognostic bitwise unchanged; (2) omega is the column's surface
pressure tendency at the lowest level (sign and size); (3) the column
model's terms close the step's wind change exactly; (4) the physics'
per-process momentum rows sum to the returned tendency; (5) the driver
writes momdiag files and the run itself is unchanged; (6) refusals.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm.grids.factory import create_fv3_duo_grid  # noqa: E402

N, NG, KM = 12, 3, 5
DT = 120.0
CI = slice(NG, NG + N)


@pytest.fixture(autouse=True)
def _drop_compiled_graphs():
    yield
    jax.clear_caches()


@pytest.fixture(scope="module")
def grid():
    return create_fv3_duo_grid(N, NG)


def _dyn(grid, **cfg):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoConfig, FV3DuoDynamicsModel)
    return FV3DuoDynamicsModel(grid, FV3DuoConfig(km=KM, n_split=2, **cfg))


def _rayleigh():
    # boundary-layer Rayleigh friction: a wind tendency with no moisture
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.gravity_wave_drag.config import (
        GravityWaveDragConfig)
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.microphysics.config import (
        MicrophysicsConfig)
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    # every other scheme OFF explicitly (PhysicsConfig() defaults are not)
    cfg = PhysicsConfig(
        radiation=RadiationConfig(scheme="none"),
        convection=ConvectionConfig(scheme="none"),
        turbulence=TurbulenceConfig(scheme="none"),
        microphysics=MicrophysicsConfig(scheme="none"),
        gravity_wave_drag=GravityWaveDragConfig(scheme="rayleigh"))
    kw = dict(model_type="mpas", dt=DT, surface_bulk_coeffs=None)
    return (make_physics(cfg, **kw),
            make_physics(cfg, momentum_rows=True, **kw))


def _eq(a, b):
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_omega_diag_leaves_the_prognostics_bitwise(grid):
    off, on = _dyn(grid), _dyn(grid, omega_diag=True)
    b_off = b_on = off.dcmip16_initial_state(n_tracers=1)
    for _ in range(3):
        b_off, b_on = off.step(b_off, DT), on.step(b_on, DT)
    for k in ("state", "press", "q"):
        _eq(b_off[k], b_on[k])
    assert float(jnp.abs(b_off["omga"]).max()) == 0.0
    assert off.last_pre_remap is None
    assert on.last_pre_remap is not None
    assert float(jnp.abs(b_on["omga"][:, CI, CI]).max()) > 0.0


def test_lowest_level_omega_is_the_surface_pressure_tendency(grid):
    on = _dyn(grid, omega_diag=True)
    b0 = on.step(on.dcmip16_initial_state(n_tracers=1), DT)
    b1 = on.step(b0, DT)
    dps = (np.asarray(b1["press"]["ps"]) - np.asarray(b0["press"]["ps"]))[
        :, CI, CI].ravel() / DT
    om = np.asarray(b1["omga"])[:, CI, CI, -1].ravel()
    # the lowest centre sits at bk ~ 1: omega there ~ dp_s/dt (the missing
    # V.grad(p) term and the half-layer offset are small)
    assert np.corrcoef(om, dps)[0, 1] > 0.9
    assert 0.5 < np.std(om) / np.std(dps) < 2.0


@pytest.fixture(scope="module")
def cols(grid):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import (
        FV3DuoColumnModel)
    off = FV3DuoColumnModel(_dyn(grid, moist=True),
                            tracer_names=("q_v", "q_c", "q_r"))
    on = FV3DuoColumnModel(_dyn(grid, moist=True, omega_diag=True),
                           tracer_names=("q_v", "q_c", "q_r"),
                           momentum_budget_diag=True)
    return off, on


def test_column_budget_closes_and_the_run_is_unchanged(cols):
    off, on = cols
    fn_off, fn_on = _rayleigh()
    ic = off.dyn.dcmip16_initial_state(n_tracers=3)
    s_off, s_on = off.from_bundle(ic), on.from_bundle(ic)
    u0, v0 = np.asarray(s_on.u.data), np.asarray(s_on.v.data)
    for _ in range(2):
        s_off = off.step(s_off, DT, physics_fn=fn_off)
        s_on = on.step(s_on, DT, physics_fn=fn_on)
    for k in ("state", "press", "q"):
        _eq(s_off.native[k], s_on.native[k])
    # NaN == NaN passes assert_array_equal: the run itself must be finite
    assert np.isfinite(np.asarray(s_on.native["state"]["pt"])[:, CI, CI]).all()
    m = on.pop_momentum_budget()
    assert int(m["n_steps"]) == 2 and on.pop_momentum_budget() is None
    for c, x0, x1 in (("u", u0, s_on.u.data), ("v", v0, s_on.v.data)):
        tot = m[f"d{c}_lag"] + m[f"d{c}_remap"] + m[f"d{c}_phys"]
        want = (np.asarray(x1) - x0) / (2 * DT)
        np.testing.assert_allclose(tot, want, rtol=0,
                                   atol=1e-12 * np.abs(want).max(), err_msg=c)
    for k in ("du_lag", "du_remap", "du_phys", "dv_phys", "dpdt_lagrangian"):
        assert np.abs(m[k]).max() > 0.0, k
    rows = m["momentum_rows"]
    np.testing.assert_allclose(rows[:, :, 0].sum(axis=1), m["du_phys_ret"],
                               rtol=0, atol=1e-12 * np.abs(m["du_phys_ret"]).max())
    from legoesm.diagnostics.process_ledger import ROW_OTHER
    assert np.abs(rows[:, ROW_OTHER]).max() > 0.0
    assert np.abs(np.delete(rows, ROW_OTHER, axis=1)).max() == 0.0


def test_every_physics_variant_publishes_the_rows(cols):
    """A step with no active module still carries (zero) rows: the cadence
    cache and the column model's running sum need one structure."""
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.microphysics.config import (
        MicrophysicsConfig)
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    off = PhysicsConfig(radiation=RadiationConfig(scheme="none"),
                        convection=ConvectionConfig(scheme="none"),
                        turbulence=TurbulenceConfig(scheme="none"),
                        microphysics=MicrophysicsConfig(scheme="none"))
    _, on = cols
    st = on.from_bundle(on.dyn.dcmip16_initial_state(n_tracers=3))
    fn = make_physics(off, model_type="mpas", dt=DT, surface_bulk_coeffs=None,
                      momentum_rows=True)
    t = fn(st, on.mesh, on.sigma_coord)
    t = t[0] if isinstance(t, tuple) else t
    assert t.momentum_rows.data.shape == (6 * N * N, 7, 2, KM)
    assert float(jnp.abs(t.momentum_rows.data).max()) == 0.0


def test_refusals(grid):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import (
        FV3DuoColumnModel)
    with pytest.raises(ValueError, match="omega_diag=True"):
        FV3DuoColumnModel(_dyn(grid), momentum_budget_diag=True)
    on = FV3DuoColumnModel(_dyn(grid, omega_diag=True),
                           momentum_budget_diag=True)
    st = on.from_bundle(on.dyn.dcmip16_initial_state(n_tracers=3))
    with pytest.raises(ValueError, match="needs a physics_fn"):
        on.step(st, DT)
    fn_rowless, _ = _rayleigh()
    with pytest.raises(ValueError, match="published no momentum_rows"):
        on.step(st, DT, physics_fn=fn_rowless)
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    with pytest.raises(ValueError, match="momentum_rows"):
        make_physics(PhysicsConfig(), model_type="hydrostatic",
                     momentum_rows=True)


def test_config_refuses_other_lanes(tmp_path):
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="cubed_sphere", resolution=N, nlev=KM),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="fv3_duo",
                            dt=1920.0, column_lane=False),
        output=OutputConfig(output_dir=str(tmp_path), momentum_budget_diag=True))
    errs = " ".join(str(e) for e in _strict_errors(cfg))
    assert "momentum_budget_diag" in errs
    cfg2 = cfg._replace(dycore=cfg.dycore._replace(column_lane=True),
                        output=cfg.output._replace(checkpoint_days=0))
    assert "checkpoint_days must be > 0" in " ".join(
        str(e) for e in _strict_errors(cfg2))


def _strict_errors(cfg):
    try:
        cfg.validate_strict()
    except ValueError as e:
        return [e]
    return []


@pytest.mark.skipif(jax.device_count() != 1,
                    reason="the diagnostic is single-device (refused on a "
                           "face-sharded layout)")
def test_driver_writes_momdiag_and_the_run_is_unchanged(tmp_path):
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
    from legoesm.driver.model_driver import ModelDriver

    from legoesm.core.precision import (
        clear_module_overrides, get_module_overrides, get_policy,
        set_module_override, set_policy)
    policy, overrides = get_policy(), get_module_overrides()
    try:
        _driver_runs(tmp_path, DycoreConfig, ExperimentConfig, GridConfig,
                     OutputConfig, ModelDriver)
    finally:        # the driver sets the process-wide precision policy
        set_policy(policy)
        clear_module_overrides()
        for mod, roles in overrides.items():
            set_module_override(
                mod, **{r: jnp.dtype(v).name for r, v in roles.items()})


def _driver_runs(tmp_path, DycoreConfig, ExperimentConfig, GridConfig,
                 OutputConfig, ModelDriver):
    def run(d, on, days=1.0, ckpt=1.0):
        cfg = ExperimentConfig(
            grid=GridConfig(grid_type="cubed_sphere", resolution=N, nlev=KM),
            dycore=DycoreConfig(model_type="hydrostatic",
                                discretization="fv3_duo", dt=600.0,
                                column_lane=True, energy_fixer=False),
            days=days, radiation="none", convection="none",
            microphysics="none", turbulence="none",
            gravity_wave_drag="rayleigh", precision="fp64",
            output=OutputConfig(diag_days=0, checkpoint_days=ckpt,
                                output_dir=str(d), momentum_budget_diag=on))
        drv = ModelDriver(cfg, output_dir=d)
        drv.setup()
        assert drv.run() == "COMPLETED"
        return drv
    a = run(tmp_path / "off", False)
    b = run(tmp_path / "on", True)
    for k in ("state", "press", "q"):
        _eq(a.state.native[k], b.state.native[k])
    assert not list((tmp_path / "off").glob("momdiag_day_*.npz"))
    files = sorted((tmp_path / "on").glob("momdiag_day_*.npz"))
    assert len(files) == 1
    z = np.load(files[0])
    assert int(z["n_steps"]) == 144          # 1 day at 600 s
    assert z["momentum_rows"].shape == (6 * N * N, 7, 2, KM)
    assert z["dpdt_lagrangian"].shape == (6 * N * N, KM)
    # a run ending between checkpoints writes its trailing window with the
    # final checkpoint (1.5 days: day 1, then 72 steps to day 1.5, its own file)
    run(tmp_path / "tail", True, days=1.5)
    assert (tmp_path / "tail" / "momdiag_day_0001.npz").exists()
    tail = np.load(tmp_path / "tail" / "momdiag_day_0001_step216.npz")
    assert int(tail["n_steps"]) == 72
    with pytest.raises(ValueError, match="shorter than one timestep"):
        run(tmp_path / "tiny", True, ckpt=1e-3)    # 86.4 s < dt
