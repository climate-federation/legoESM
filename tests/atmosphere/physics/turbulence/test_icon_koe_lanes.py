"""ICON KOE smoke checks on the native spectral and column host entry points."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig
from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
from legoesm.atmosphere.physics.convection.config import ConvectionConfig
from legoesm.atmosphere.physics.physics_state import init_physics_state
from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig, RadiationConfig
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.atmosphere.physics.turbulence.integration import icon_hydrostatic_initial_inputs
from legoesm.grids.vertical import create_sigma_coordinate

NLEV = 8
DT = 60.


def _latlon():
    from legoesm.atmosphere.dynamics.gcm.latlon_cgrid_column import LatLonCGridColumnModel
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, CGridLatLonPrimitiveEquationModel,
        hydrostatic_to_cgrid,
    )
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_latlon
    from legoesm.grids.latlon import create_latlon_grid

    grid = create_latlon_grid(8, 16, dtype=jnp.float64)
    sigma = create_sigma_coordinate(NLEV)
    hs = held_suarez_init_latlon(grid, sigma, T_init=280.)
    native = hydrostatic_to_cgrid(hs, grid)
    native = native._replace(tracers={
        "q_v": jnp.full_like(native.T, 5e-3), "q_c": jnp.zeros_like(native.T),
    })
    dyn = CGridLatLonPrimitiveEquationModel(
        grid, sigma, CGridLatLonPrimitiveEquationConfig(), dt=DT)
    model = LatLonCGridColumnModel(dyn)
    return model, model.from_bundle(native), sigma


def _fv3(*, microphysics_config=None):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import FV3DuoColumnModel
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoConfig, FV3DuoDynamicsModel,
    )
    from legoesm.core.tracers import option_tracers
    from legoesm.grids.factory import create_fv3_duo_grid

    grid = create_fv3_duo_grid(8, 3)
    # The native analytic eta table supports L5/L10. ICON needs at least L7.
    dyn = FV3DuoDynamicsModel(grid, FV3DuoConfig(
        km=10, n_split=2, moist=True, omega_diag=microphysics_config is not None))
    names = ("q_v", "q_c", "q_r")
    if microphysics_config is not None:
        names += tuple(tracer.name for tracer in option_tracers(microphysics_config))
    model = FV3DuoColumnModel(dyn, tracer_names=names, microphysics_config=microphysics_config)
    native = dyn.dcmip16_initial_state()
    # Seed physical condensate slots as the FV3 column driver does.
    q_v, = native["q"]
    native["q"] = [q_v, *(jnp.zeros_like(q_v) for _ in names[1:])]
    state = model.from_bundle(native)
    return model, state, model.sigma_coord


def _spectral_state():
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import isothermal_rest_state_spectral
    from legoesm.core.field import Field
    from legoesm.grids.gaussian import create_gaussian_grid

    grid = create_gaussian_grid(4, dealiasing="quadratic")
    sigma = create_sigma_coordinate(NLEV)
    shape = (grid.n_lat, grid.n_lon, NLEV)
    state = isothermal_rest_state_spectral(
        grid, sigma, T_init=285., p_s_init=1e5, tracers={
            "q_v": Field(jnp.full(shape, 6e-3), name="q_v"),
            "q_c": Field(jnp.full(shape, 1e-5), name="q_c"),
        })
    return grid, sigma, state


def _spectral_columns():
    from legoesm.atmosphere.dynamics.gcm.spectral_column import SpectralColumnModel
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralPEConfig, SpectralPrimitiveEquationModel,
    )

    grid, sigma, native = _spectral_state()
    config = SpectralPEConfig(time_integrator="ssp_rk54", fix_mass=False,
                              anchor_mass_to_initial=False)
    model = SpectralColumnModel(SpectralPrimitiveEquationModel(grid, sigma, config))
    return model, model.from_bundle(native), sigma


def test_koe_icon_nh_refuses_missing_water_fluxes(tmp_path):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
    from legoesm.driver.model_driver import ModelDriver

    config = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=1, nlev=NLEV),
        dycore=DycoreConfig(model_type="nonhydrostatic", discretization="icon",
                          dt=DT, column_lane=True, fix_mass=False, energy_fixer=False),
        precision="fp64", turbulence="icon_turb", radiation="rrtmgp",
        cloud_scheme="icon_koe", convection="none", microphysics="kessler",
        gravity_wave_drag="none",
        output=OutputConfig(diag_days=0, checkpoint_days=0, output_dir=str(tmp_path)),
    )
    with pytest.raises(NotImplementedError, match="icon_turb.*sedimentation fluxes"):
        ModelDriver(config, output_dir=tmp_path).setup()


def _seed(config, state, grid, coord, land, forcing):
    nlev = state.T.data.shape[-1]
    ncol = state.p_s.data.size
    initial = icon_hydrostatic_initial_inputs(
        config.turbulence, state, grid, coord, DT,
        T_sfc=forcing["T_sfc"], land_frac=land, forcing=forcing)
    seed = init_physics_state(ncol, nlev, config, icon_turb_initial=initial)
    if config.radiation.cloud_scheme == "icon_koe":
        seed = seed._replace(qc_sgs=seed.qc_sgs.at[:, 0, -1].set(1e-6))
    return seed


@pytest.fixture
def config():
    return PhysicsConfig(
        convection=ConvectionConfig(scheme="none"),
        turbulence=TurbulenceConfig(scheme="icon_turb"),
        radiation=RadiationConfig(
            scheme="rrtmgp", cloud_scheme="icon_koe",
            rrtmgp=RRTMGPConfig(include_clouds=True)),
    )


@pytest.mark.parametrize("lane", ["latlon_cgrid", "fv3_duo", "fv3_duo_omega", "spectral_column"])
def test_koe_column_host(lane, config):
    if lane == "fv3_duo_omega":
        from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig

        # Select the host omega path while exercising the same KOE kernel.
        model, state, sigma = _fv3(
            microphysics_config=MicrophysicsConfig(scheme="icon_cloudice2mom"))
    else:
        builders = {"latlon_cgrid": _latlon, "fv3_duo": _fv3, "spectral_column": _spectral_columns}
        model, state, sigma = builders[lane]()
    land = jnp.zeros_like(state.p_s.data)
    forcing = {"T_sfc": state.T.data[..., -1] + 2., "sea_ice_frac": land}
    seed = _seed(config, state, model.mesh, sigma, land, forcing)
    physics = make_physics(config, "mpas", dt=DT, f_land=land)
    if lane == "fv3_duo_omega":
        from legoesm.atmosphere.physics.turbulence.icon_turb import ICON_TURB_KINEMATICS
        from legoesm.atmosphere.physics.turbulence.integration import HOST_OMEGA_FORCING_KEY

        def check_forcing(columns, grid, coord, *, phys_state, forcing):
            assert forcing[HOST_OMEGA_FORCING_KEY].shape == columns.T.data.shape
            assert all(value.shape == columns.T.data.shape
                       for value in forcing[ICON_TURB_KINEMATICS])
            return physics(columns, grid, coord, phys_state=phys_state, forcing=forcing)

        physics_fn = check_forcing
    else:
        physics_fn = physics
    assert np.isfinite(state.T.data).all(), "initial temperature"
    assert np.isfinite(seed.icon_turb_state).all(), "cold-start turbulence"
    new = model.step(state, DT, physics_fn=physics_fn, phys_state=seed, forcing=forcing)
    assert np.isfinite(new.T.data).all()
    updated = model._phys_state
    assert np.isfinite(updated.icon_turb_state).all()
    assert np.isfinite(updated.qc_sgs).all()
    assert bool(jnp.any(updated.qc_sgs != seed.qc_sgs))


def _spectral_koe_case(config):
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import grid_view_state

    grid, sigma, state = _spectral_state()
    grid_state = grid_view_state(state, grid, sigma)
    land = jnp.zeros_like(grid_state.p_s.data)
    forcing = {
        "T_sfc": jnp.full((land.size,), constants.T_freeze + 13.85),
        "sea_ice_frac": land,
    }
    seed = _seed(config, grid_state, grid, sigma, land, forcing)
    return grid, sigma, state, grid_state.p_s.data, land, forcing, seed


def test_koe_spectral_host(config):
    grid, sigma, state, _, land, forcing, seed = _spectral_koe_case(config)
    physics = make_physics(config, "spectral_pe", dt=DT, f_land=land)
    tendency, updated = jax.jit(lambda s, ps: physics(
        s, grid, sigma, phys_state=ps, forcing=forcing))(state, seed)
    assert np.isfinite(tendency.T_hat.data).all()
    assert np.isfinite(updated.icon_turb_state).all()
    assert np.isfinite(updated.qc_sgs).all()
    assert bool(jnp.any(updated.qc_sgs != seed.qc_sgs))


def test_spectral_koe_heating_in_ledger(config, monkeypatch):
    from legoesm.atmosphere.physics.clouds import icon_cloud_cover
    from legoesm.diagnostics.column_integrals import column_mass_integral
    from legoesm.diagnostics.process_ledger import ROW_OTHER
    from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d

    grid, sigma, state, p_s, land, forcing, seed = _spectral_koe_case(config)
    run_koe = icon_cloud_cover.run_icon_koe
    heating = []

    def capture_heating(*args, **kwargs):
        clouds = run_koe(*args, **kwargs)
        heating.append(clouds.ttend_clcov.reshape(*p_s.shape, NLEV))
        return clouds

    monkeypatch.setattr(icon_cloud_cover, "run_icon_koe", capture_heating)
    physics = make_physics(config, "spectral_pe", dt=DT, f_land=land, budget_ledger=True)
    tendency, _, ledger, precip = physics(
        state, grid, sigma, phys_state=seed, forcing=forcing, return_sfc_precip=True)
    heat, = heating
    dp = sigma.layer_thickness_dp(p_s)
    projected = sh_synthesis_3d(grid, sh_analysis_3d(grid, heat))
    expected = constants.c_pd * column_mass_integral(projected, p_s, sigma.dsigma, dp=dp)
    assert np.max(np.abs(expected)) > 1.
    np.testing.assert_allclose(
        ledger[:, ROW_OTHER, 1], expected.reshape(-1), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(ledger[:, ROW_OTHER, 0], 0.)
    total = sh_synthesis_3d(grid, tendency.T_hat.data)
    expected_total = constants.c_pd * column_mass_integral(total, p_s, sigma.dsigma, dp=dp)
    np.testing.assert_allclose(
        ledger.sum(axis=1)[:, 1], expected_total.reshape(-1), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(precip[0], 0.)


def test_spectral_koe_shares_config_with_convection(config, monkeypatch):
    from legoesm.atmosphere.physics.clouds import icon_cloud_cover
    from legoesm.atmosphere.physics.convection import integration

    koe = config.icon_koe._replace(tiedtke_type_rel_width=0., lsgs_cond=False)
    config = config._replace(icon_koe=koe, convection=ConvectionConfig(scheme="bechtold"))
    grid, sigma, state, _, land, forcing, seed = _spectral_koe_case(config)
    convection = integration.bechtold_convection
    run_koe = icon_cloud_cover.run_icon_koe
    seen = []

    def capture_convection(*args, **kwargs):
        seen.append(kwargs.get("koe_config"))
        return convection(*args, **kwargs)

    def capture_koe(*args, **kwargs):
        seen.append(kwargs.get("config"))
        return run_koe(*args, **kwargs)

    monkeypatch.setattr(integration, "bechtold_convection", capture_convection)
    monkeypatch.setattr(icon_cloud_cover, "run_icon_koe", capture_koe)
    physics = make_physics(config, "spectral_pe", dt=DT, f_land=land)
    physics(state, grid, sigma, phys_state=seed, forcing=forcing)
    assert len(seen) == 2 and all(item is koe for item in seen)


def test_koe_unknown_host_has_no_carry_path(config):
    with pytest.raises(ValueError, match="no supported ICON KOE carry path"):
        make_physics(config, "unknown")


@pytest.mark.parametrize("field, value, message", [
    ("get_sst_sic", None, "requires host SST/SIC"),
    ("rad_update_steps", 2, "requires every-step radiation"),
    ("cld_macmic_num_steps", 2, "requires cld_macmic_num_steps=1"),
    ("radiation", "gray", "requires radiation='rrtmg' or 'rrtmgp'"),
    ("budget_ledger", True, "budget_ledger is not wired through the spectral driver"),
    ("_carry_aux", None, r"requires PhysicsState\.icon_turb_state"),
    ("_carry_aux", {}, r"requires PhysicsState\.icon_turb_state"),
])
def test_koe_spectral_driver_guards(tmp_path, field, value, message, monkeypatch, caplog):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
    from legoesm.driver.model_driver import ModelDriver
    from legoesm.grids import topography

    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="gaussian", resolution=8, nlev=NLEV, vertical_coord="sigma"),
        dycore=DycoreConfig(discretization="spectral", time_integrator="leapfrog_si",
                           energy_fixer=False, dt=DT),
        output=OutputConfig(checkpoint_days=0, diag_days=0),
        days=DT / 86400, dataset="analytical", precision="fp64",
        radiation="rrtmgp", turbulence="icon_turb", cloud_scheme="icon_koe",
        convection="none", microphysics="kessler", gravity_wave_drag="none",
    )
    if field == "get_sst_sic":
        cfg = cfg._replace(subgrid_orography_path=str(tmp_path / "subgrid.nc"))
        monkeypatch.setattr(topography, "load_subgrid_orography",
                            lambda grid, path: jnp.full_like(grid.grid_lat, 20.))
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    monkeypatch.setattr(driver.model, "step",
                        lambda *args, **kwargs: pytest.fail("invalid run reached a time step"))
    if field == "get_sst_sic":
        assert "loading for ICON turbulence" in caplog.text
        np.testing.assert_array_equal(driver.physics.subgrid_topo_stddev, 20.)
    if field in cfg._fields:
        driver.config = cfg._replace(**{field: value})
    elif field == "budget_ledger":
        driver.config = cfg._replace(output=cfg.output._replace(budget_ledger=value))
    else:
        setattr(driver, field, value)
    if field in ("radiation", "budget_ledger"):
        with pytest.raises(ValueError, match=message):
            driver.config.validate_strict()
    error = NotImplementedError if field in ("rad_update_steps", "budget_ledger") else ValueError
    if field == "_carry_aux":
        driver._loaded_checkpoint_step_day = (0, 0.)
    with pytest.raises(error, match=message):
        driver._run_spectral()


def test_direct_koe_rejects_incompatible_radiation():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import build_physics_pipeline
    from legoesm.grids.latlon import create_latlon_grid

    cfg = ExperimentConfig(turbulence="icon_turb", radiation="gray", cloud_scheme="icon_koe")
    with pytest.raises(ValueError, match="requires radiation='rrtmg' or 'rrtmgp'"):
        build_physics_pipeline(create_latlon_grid(4, 8), create_sigma_coordinate(NLEV), cfg)


@pytest.mark.parametrize("joint_path", ["icon_bechtold", "tofd"])
def test_mpas_koe_refuses_unmapped_joint_path_at_construction(config, joint_path):
    if joint_path == "icon_bechtold":
        config = config._replace(convection=ConvectionConfig(
            scheme="bechtold", bechtold=config.convection.bechtold._replace(
                use_ifs_ascent=True, ifs_variant="icon")))
        kwargs = {"icon_mtnmask": jnp.zeros(1, dtype=bool)}
        message = "ICON Bechtold requires a KOE plume mapping"
    else:
        config = config._replace(tofd_beljaars=True)
        kwargs = {}
        message = "select the KOE/TOFD radiation ordering"

    no_koe = config._replace(radiation=config.radiation._replace(cloud_scheme="none"))
    assert callable(make_physics(no_koe, "mpas", dt=DT, **kwargs))
    with pytest.raises(ValueError, match=message):
        make_physics(config, "mpas", dt=DT, **kwargs)


def test_direct_koe_refuses_icon_bechtold_at_construction():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import build_physics_pipeline
    from legoesm.grids.latlon import create_latlon_grid

    cfg = ExperimentConfig(
        turbulence="icon_turb", radiation="rrtmgp", cloud_scheme="icon_koe",
        convection="bechtold", bechtold_use_ifs_ascent=True, bechtold_ifs_variant="icon",
    )
    grid = create_latlon_grid(4, 8)
    sigma = create_sigma_coordinate(NLEV)
    with pytest.raises(ValueError, match="ICON Bechtold requires a KOE plume mapping"):
        build_physics_pipeline(grid, sigma, cfg)


@pytest.mark.parametrize("field, width", [("tiedtke_type_rel_width", float("nan")),
                                           ("ice_presence_rel_width", float("inf"))])
def test_koe_run_config_rejects_nonfinite_widths(field, width):
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import build_physics_pipeline
    from legoesm.grids.latlon import create_latlon_grid

    cfg = ExperimentConfig(
        turbulence="icon_turb", radiation="rrtmgp", cloud_scheme="icon_koe", convection="none",
        icon_koe=IconCloudCoverConfig()._replace(**{field: width}),
    )
    with pytest.raises(ValueError, match=field):
        cfg.validate_strict()
    with pytest.raises(ValueError, match=field):
        build_physics_pipeline(create_latlon_grid(4, 8), create_sigma_coordinate(NLEV), cfg)


def test_mpas_step_zero_checkpoint_requires_icon_carry(tmp_path, monkeypatch):
    from legoesm.atmosphere.physics.turbulence import integration
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
    from legoesm.driver.model_driver import ModelDriver

    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=1, nlev=NLEV, vertical_coord="sigma"),
        dycore=DycoreConfig(discretization="mpas", dt=DT, fix_mass=False, energy_fixer=False),
        output=OutputConfig(checkpoint_days=0, diag_days=0),
        days=DT / 86400, dataset="analytical", precision="fp64",
        radiation="rrtmgp", turbulence="icon_turb", cloud_scheme="icon_koe",
        convection="none", microphysics="kessler", gravity_wave_drag="none",
    )
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    checkpoint = tmp_path / "empty-physics.npz"
    np.savez(checkpoint, step=0, day=0.)
    monkeypatch.setattr(driver, "_check_checkpoint_version_drift", lambda path: None)
    state = driver.state
    with pytest.raises(ValueError, match=r"requires PhysicsState\.icon_turb_state"):
        driver.load_checkpoint(checkpoint)
    assert driver.state is state
    driver._loaded_checkpoint_step_day = (0, 0.)
    monkeypatch.setattr(integration, "icon_hydrostatic_initial_inputs",
                        lambda *args, **kwargs: pytest.fail("restart entered the ICON cold start"))
    with pytest.raises(ValueError, match=r"requires PhysicsState\.icon_turb_state"):
        driver._run_column()


@pytest.mark.parametrize("scenario", ["seed", "land_skin", "step_zero_restart"])
def test_direct_koe_seed_uses_resolved_radiation_and_land_skin(tmp_path, monkeypatch, scenario):
    from legoesm.atmosphere.physics import physics_state
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig,
        experiment_config_from_dict, experiment_config_to_dict,
    )
    from legoesm.driver.model_driver import ModelDriver

    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=4, nlev=NLEV, vertical_coord="sigma"),
        dycore=DycoreConfig(discretization="finite_volume", dt=DT, energy_fixer=False),
        output=OutputConfig(checkpoint_days=0, diag_days=0),
        days=DT / 86400, dataset="analytical", precision="fp64",
        radiation="rrtmg", turbulence="icon_turb", cloud_scheme="icon_koe",
        convection="none", microphysics="kessler", gravity_wave_drag="none",
    )
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()

    class SeedReached(Exception):
        pass

    def check_seed(ncol, nlev, seed_config, **kwargs):
        if driver.config.cloud_scheme == "icon_koe":
            resolved = driver.physics.radiation_config
            assert seed_config.radiation.scheme == cfg.radiation
            assert seed_config.radiation.cloud_scheme == "icon_koe"
            assert seed_config.radiation.rrtmgp is resolved["scheme"]
            assert seed_config.radiation.orbit is resolved["orbit"]
        else:
            assert seed_config.radiation == RadiationConfig(cloud_scheme="none")
        raise SeedReached

    if scenario == "seed":
        monkeypatch.setattr(physics_state, "init_physics_state", check_seed)
        for cloud_scheme in ("icon_koe", "none"):
            koe = (IconCloudCoverConfig(lsgs_cond=False, tiedtke_type_rel_width=0.)
                   if cloud_scheme == "icon_koe" else None)
            driver.config = cfg._replace(cloud_scheme=cloud_scheme, icon_koe=koe)
            assert experiment_config_from_dict(experiment_config_to_dict(driver.config)) == driver.config
            driver._create_physics()
            assert driver.physics.icon_koe_config is koe
            with pytest.raises(SeedReached):
                driver._prepare_run_context(0, 0.)
    elif scenario == "land_skin":
        driver.physics.run_has_no_land = False
        driver.physics.f_land = jnp.ones_like(driver.state.p_s.data)
        driver._carry_aux = {"T_land": None}
        with pytest.raises(ValueError, match="cold start over land requires T_land"):
            driver._prepare_run_context(0, 0., restore_carry=True)
    else:
        driver._loaded_checkpoint_step_day = (0, 0.)
        with pytest.raises(ValueError, match=r"requires PhysicsState\.icon_turb_state"):
            driver._prepare_run_context(0, 0., restore_carry=True)


def test_icon_macmic_preserves_incoming_sso_for_every_substep(config, monkeypatch):
    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    from legoesm.atmosphere.physics.turbulence import icon_turb

    model, state, sigma = _latlon()
    state = state._replace(tracers={
        **state.tracers, "q_r": state.tracers["q_c"].replace(name="q_r"),
    })
    config = config._replace(radiation=RadiationConfig(scheme="none"),
                             microphysics=MicrophysicsConfig(scheme="kessler"))
    land = jnp.zeros_like(state.p_s.data)
    forcing = {"T_sfc": state.T.data[..., -1] + 2., "sea_ice_frac": land}
    seed = _seed(config, state, model.mesh, sigma, land, forcing)
    ut_sso = jnp.full_like(state.T.data, 1e-5)
    vt_sso = jnp.full_like(state.T.data, -2e-5)
    seed = seed._replace(
        icon_turb_state=icon_turb.with_icon_sso(seed.icon_turb_state, ut_sso, vt_sso))
    forcing = icon_turb.with_icon_turb_kinematics(
        forcing, seed, model.grid_of(state.u.data), model.grid_of(state.v.data), model.grid)
    diffusion = icon_turb._diffusion
    received = []

    def capture(*args, **kwargs):
        jax.debug.callback(lambda u, v: received.append((u, v)),
                           kwargs["ut_sso"], kwargs["vt_sso"], ordered=True)
        return diffusion(*args, **kwargs)

    monkeypatch.setattr(icon_turb, "_diffusion", capture)
    physics = make_physics(config, "mpas", dt=DT, f_land=land, cld_macmic_num_steps=2)
    _, updated = physics(state, model.mesh, sigma, phys_state=seed, forcing=forcing)
    jax.effects_barrier()
    assert len(received) == 2
    for u, v in received:
        np.testing.assert_array_equal(u, ut_sso)
        np.testing.assert_array_equal(v, vt_sso)
    carry = icon_turb.unpack_icon_turb_carry(updated.icon_turb_state)
    np.testing.assert_array_equal(carry.ut_sso, 0.)
    np.testing.assert_array_equal(carry.vt_sso, 0.)
