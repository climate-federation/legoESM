"""Public ICON TTE steps and restart payloads across column layouts."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel
from legoesm.atmosphere.physics.combined import PhysicsConfig
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.atmosphere.physics.turbulence.icon_vdiff import (
    ICON_VDIFF_CHECKPOINT_KEY, init_icon_vdiff_state,
)
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
from legoesm.driver.model_driver import ModelDriver


@pytest.mark.parametrize("grid,disc,res,column,compiled,microphysics", [
    ("latlon", "finite_volume", 8, False, False, "none"),
    ("latlon", "finite_volume", 8, False, False, "icon_cloudice2mom"),
    ("latlon", "latlon_cgrid", 8, False, True, "none"),
    ("latlon", "latlon_cgrid", 8, True, True, "none"),
    ("gaussian", "spectral", 3, False, True, "none"),
    ("gaussian", "spectral", 3, True, True, "none"),
    ("cubed_sphere", "fv3_duo", 12, True, True, "none"),
    ("mpas", "mpas", 3, False, True, "none"),
])
def test_public_lane_step_and_checkpoint(tmp_path, grid, disc, res, column, compiled, microphysics):
    dt = 10.0
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type=grid, resolution=res, nlev=5),
        dycore=DycoreConfig(
            discretization=disc, column_lane=column, dt=dt,
            energy_fixer=False, time_integrator="ssp_rk54" if disc == "spectral" else "auto",
        ),
        radiation="none", convection="none", microphysics=microphysics,
        gravity_wave_drag="none", turbulence="icon_vdiff", dataset="analytical",
        precision="fp64", days=dt / 86400.0,
        output=OutputConfig(diag_days=0, checkpoint_days=0),
    )
    driver = ModelDriver(cfg, output_dir=tmp_path / "run")
    driver.setup()
    assert driver.run(compiled=compiled) == "COMPLETED"
    carry = (driver._mpas_phys_state.icon_vdiff_state if cfg.column_loop_lane
             else driver._carry_aux[ICON_VDIFF_CHECKPOINT_KEY])
    want_shape = (driver.grid.grid_n_columns, 2, cfg.grid.nlev)
    assert carry.shape == want_shape
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(driver.state))
    assert np.isfinite(carry).all()
    seed = init_icon_vdiff_state(want_shape[0], want_shape[-1], carry.dtype)
    assert np.any(carry != seed)
    driver.save_checkpoint(1, cfg.days)
    checkpoint, = (tmp_path / "run").glob("checkpoint_day_*.npz")
    resumed = ModelDriver(cfg, output_dir=tmp_path / "resume")
    resumed.setup()
    assert resumed.load_checkpoint(checkpoint) == (1, cfg.days)
    np.testing.assert_array_equal(resumed._carry_aux[ICON_VDIFF_CHECKPOINT_KEY], carry)


@pytest.mark.parametrize("scheme", ["icon_vdiff", "louis"])
def test_scm_public_step(scheme):
    nlev = 5
    scm = SingleColumnModel.create(
        physics_config=PhysicsConfig(turbulence=TurbulenceConfig(scheme=scheme)),
        nlev=nlev, dt=10.0, T_profile=jnp.linspace(240., 288., nlev),
        q_v_profile=jnp.linspace(0.001, 0.006, nlev),
        q_c_profile=jnp.full(nlev, 1e-5), u=4.0, v=-1.0,
    )
    prior = scm.phys_state
    if scheme == "louis":
        baseline, _ = scm.pure_step(scm.state, prior, scm.t_seconds)
        changed, _ = scm.pure_step(
            scm.state, prior._replace(icon_vdiff_state=jnp.ones((1, 2, nlev))),
            scm.t_seconds)
        for before, after in zip(jax.tree.leaves(baseline), jax.tree.leaves(changed), strict=True):
            assert np.asarray(before).tobytes() == np.asarray(after).tobytes()
    scm.step()
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(scm.state))
    if scheme == "icon_vdiff":
        assert scm.phys_state.icon_vdiff_state.shape == (1, 2, nlev)
        assert np.any(scm.phys_state.icon_vdiff_state != prior.icon_vdiff_state)


@pytest.mark.parametrize("dycore,reason", [
    (DycoreConfig(model_type="nonhydrostatic", discretization="icon", column_lane=True),
     "conservative moist remapping"),
    (DycoreConfig(model_type="nonhydrostatic"), "CD-grid drops PhysicsState"),
    (DycoreConfig(discretization="fv3_duo"), "needs dycore.column_lane=True"),
    (DycoreConfig(discretization="speedy"), "no TTE carry"),
])
def test_host_cannot_apply_icon_vdiff(dycore, reason):
    with pytest.raises(ValueError, match=reason):
        ExperimentConfig(turbulence="icon_vdiff", dycore=dycore).validate_icon_vdiff_lane()


def test_structured_cube_physics():
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init
    from legoesm.atmosphere.physics.combined import make_physics
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.vertical import create_sigma_coordinate

    grid, sigma = create_cubed_sphere(4), create_sigma_coordinate(5)
    state = held_suarez_init(grid, sigma)
    state = state._replace(
        u=state.u.replace(data=jnp.full_like(state.T.data, 4.0)),
        tracers={name: state.T.replace(name=name, data=jnp.full_like(state.T.data, q))
                 for name, q in (("q_v", 0.005), ("q_c", 1e-5))},
    )
    for scheme in ("icon_vdiff", "louis"):
        cfg = PhysicsConfig(turbulence=TurbulenceConfig(scheme=scheme))
        carry = init_physics_state(grid.grid_n_columns, 5, cfg)
        step = make_physics(cfg, model_type="hydrostatic", dt=10.)
        tendency, updated = step(state, grid, sigma, carry)
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(tendency))
        if scheme == "icon_vdiff":
            assert updated.icon_vdiff_state.shape == carry.icon_vdiff_state.shape
            assert np.any(updated.icon_vdiff_state != carry.icon_vdiff_state)
        else:
            planted = carry._replace(icon_vdiff_state=jnp.ones((grid.grid_n_columns, 2, 5)))
            control, _ = step(state, grid, sigma, planted)
            for before, after in zip(jax.tree.leaves(tendency), jax.tree.leaves(control), strict=True):
                assert np.asarray(before).tobytes() == np.asarray(after).tobytes()


@pytest.mark.parametrize("scheme", ["icon_vdiff", "louis"])
def test_direct_pipeline_surface_water_budget(scheme):
    from legoesm import constants
    from legoesm.driver.physics_pipeline import build_physics_pipeline
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate

    grid = create_latlon_grid(4, 8)
    sigma = create_sigma_coordinate(5)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=4, nlev=5),
        dycore=DycoreConfig(discretization="latlon_cgrid"),
        radiation="none", convection="none", microphysics="none",
        gravity_wave_drag="none", turbulence=scheme,
        slab_land_active=True, surface_tiled=True,
    )
    pipe = build_physics_pipeline(grid, sigma, cfg)
    shape = grid.grid_shape_2d
    zero = jnp.zeros(shape, dtype=jnp.float64)
    base = jnp.zeros(shape + (5,), dtype=zero.dtype)
    T = base + jnp.linspace(230., 283., 5)
    ps = zero + 1e5
    pipe.f_land = zero + 0.25
    carry = init_icon_vdiff_state(grid.grid_n_columns, 5, T.dtype)
    step = pipe.physics_step_no_rad
    args = (T, ps, base + 0.003, base + 1e-5, base, zero.ravel(),
            base + 4., base - 1., zero + 289., zero + 0.3,
            grid.grid_lat, 10., base, zero, zero, zero, zero, zero)
    kwargs = dict(phis=zero, T_land=zero + 285.)
    out = step(*args, **kwargs, icon_vdiff_state=carry if scheme == "icon_vdiff" else None)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(out))
    if scheme == "icon_vdiff":
        assert out.icon_vdiff_state.shape == carry.shape
        assert np.any(out.icon_vdiff_state != carry)
        mass = jnp.diff(sigma.pressure_at_half(ps), axis=-1) / constants.g
        np.testing.assert_allclose(
            jnp.sum(mass * (out.dq_v_dt + out.dq_c_dt), axis=-1),
            out.evap_sfc, rtol=1e-10, atol=1e-13)
        with pytest.raises(ValueError, match="icon_vdiff_state"):
            step(*args, **kwargs)
    else:
        control = step(*args, **kwargs, icon_vdiff_state=carry)._replace(icon_vdiff_state=None)
        for before, after in zip(jax.tree.leaves(out), jax.tree.leaves(control), strict=True):
            assert np.asarray(before).tobytes() == np.asarray(after).tobytes()


def test_scm_refuses_integrator_without_stage_carry():
    with pytest.raises(ValueError, match="incompatible.*stateful.*icon_vdiff"):
        SingleColumnModel.create(
            physics_config=PhysicsConfig(turbulence=TurbulenceConfig(scheme="icon_vdiff")),
            nlev=5, dt=10., T_profile=jnp.full(5, 280.),
            q_v_profile=jnp.full(5, 0.005), q_c_profile=jnp.zeros(5),
            time_integrator="rk4",
        )


@pytest.mark.parametrize("column", [False, True], ids=["unified", "column"])
def test_multilayer_land_exchange_reaches_restart(tmp_path, monkeypatch, column):
    from tests.unit.test_multilayer_land_driver import _patch_land_loaders, _small_cfg

    _patch_land_loaders(monkeypatch)
    base = _small_cfg()
    dt = 30.
    cfg = base._replace(
        dycore=base.dycore._replace(dt=dt, column_lane=column),
        turbulence="icon_vdiff", land_beta_soil=False, land_params_refresh=False,
        rad_update_steps=2, land_update_seconds=4 * dt if column else 0.,
        days=2 * dt / 86400.,
    )
    driver = ModelDriver(cfg, output_dir=tmp_path / "run")
    driver.setup()
    assert driver.run() == "COMPLETED"
    driver.save_checkpoint(2, cfg.days)
    checkpoint, = (tmp_path / "run").glob("checkpoint_day_*.npz")
    flux_keys = ("land_held_shflx", "land_held_lhflx", "land_held_evap", "land_held_qsfc")
    keys = ((*flux_keys, "land_held_icon_km", "land_held_icon_kh")
            if column else ("icon_vdiff_land",))
    held = driver._land_window if column else driver._carry_aux
    expected = {key: np.asarray(held[key]) for key in keys}
    response = np.stack(list(expected.values()), axis=-1) if column else expected[keys[0]]
    assert np.isfinite(response).all()
    assert np.any(response != 0, axis=0).all()
    # The next step lies between land solves in both lanes.
    resume_cfg = cfg._replace(days=(1 if column else 3) * dt / 86400.)
    resumed = ModelDriver(resume_cfg, output_dir=tmp_path / "resumed")
    resumed.setup()
    step, day = resumed.load_checkpoint(checkpoint)
    assert resumed.run(start_step=step, start_day=day) == "COMPLETED"
    restored = resumed._land_window if column else resumed._carry_aux
    for key in keys:
        np.testing.assert_array_equal(restored[key], expected[key])

    if column:
        with np.load(checkpoint) as data:
            payload = dict(data)
        missing_window = {k: v for k, v in payload.items()
                          if not k.startswith(("land_win_", "land_held_"))}
        missing_fluxes = {k: v for k, v in payload.items() if k not in flux_keys}
        for name, incomplete in (("window", missing_window), ("fluxes", missing_fluxes)):
            invalid = checkpoint.with_name(f"missing_land_{name}.npz")
            np.savez(invalid, **incomplete)
            with pytest.raises(ValueError, match="Checkpoint lacks held icon_vdiff land"):
                resumed.load_checkpoint(invalid)


def test_spectral_leapfrog_retains_its_lagged_state(tmp_path):
    dt = 10.
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="gaussian", resolution=3, nlev=5, vertical_coord="sigma"),
        dycore=DycoreConfig(discretization="spectral", dt=dt,
                            time_integrator="leapfrog_si", energy_fixer=False),
        radiation="none", convection="none", microphysics="none",
        gravity_wave_drag="none", turbulence="icon_vdiff", dataset="analytical",
        precision="fp64", days=dt / 86400.,
    )
    driver = ModelDriver(cfg, output_dir=tmp_path / "run")
    driver.setup()
    assert driver.run() == "COMPLETED"
    driver.save_checkpoint(1, cfg.days)
    checkpoint, = (tmp_path / "run").glob("checkpoint_day_*.npz")
    resumed = ModelDriver(cfg, output_dir=tmp_path / "resumed")
    resumed.setup()
    resumed.load_checkpoint(checkpoint)
    with np.load(checkpoint) as data:
        payload = dict(data)
    payload["icon_spectral_dt"] = dt * 2
    invalid = checkpoint.with_name("wrong_timestep.npz")
    np.savez(invalid, **payload)
    with pytest.raises(ValueError, match="checkpoint timestep mismatch"):
        resumed.load_checkpoint(invalid)
    for name in ("_state_prev", "_prev_phys_tend"):
        before = jax.tree.leaves(getattr(driver.model, name))
        after = jax.tree.leaves(getattr(resumed.model, name))
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
