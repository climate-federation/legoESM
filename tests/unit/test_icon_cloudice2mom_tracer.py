"""Production MPAS tracer lifecycle for the option-only activated ice nuclei."""
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import IconCloudice2momConfig, MicrophysicsConfig
from legoesm.atmosphere.physics.microphysics.integration import (
    get_microphysics_fn, make_microphysics_physics, min_tracer_slots,
)
from legoesm.core.tracers import N_INACT_SCHEMES, N_INACT_TRACER, make_full_moisture_registry
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
from legoesm.driver.model_driver import ModelDriver
from legoesm.driver.physics_pipeline import moisture_registry_for


def config(scheme):
    return ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=8, vertical_coord="hybrid"),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="mpas", dt=300.0),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=1),
        days=301.0 / 86400.0, dataset="analytical", distributed=False,
        n_devices=1, turbulence="none", radiation="none", convection="none",
        microphysics=scheme, gravity_wave_drag="none", cloud_scheme="none",
        precision="fp64")


def test_option_registry_and_lane_dispatch():
    scheme = "icon_cloudice2mom"
    assert scheme in N_INACT_SCHEMES
    registry = moisture_registry_for(scheme)
    assert registry.names == make_full_moisture_registry().names + (N_INACT_TRACER,)
    assert registry.n_tracers == min_tracer_slots(scheme) == 10
    tracer = registry.tracers[-1]
    assert tracer.units == "1/kg" and tracer.transported and tracer.positive_definite
    default = MicrophysicsConfig()
    assert default.scheme == "none"
    legacy = moisture_registry_for(default.scheme)
    assert legacy.names == ("q_v", "q_c", "q_r")
    assert min_tracer_slots(default.scheme) == 0
    leaf = IconCloudice2momConfig(tune_zvz0i=0.875)
    selected = MicrophysicsConfig(scheme=scheme, icon_cloudice2mom=leaf)
    name, fn, leaf = get_microphysics_fn(selected)
    assert name == scheme and callable(fn) and leaf is selected.icon_cloudice2mom
    with pytest.raises(ValueError, match="Unknown microphysics scheme"):
        get_microphysics_fn(MicrophysicsConfig(scheme="typo"))
    for lane in ("plane", "mpas_nh", "spectral_pe", "nonhydrostatic"):
        with pytest.raises(ValueError, match="n_inact.*tracer lane"):
            make_microphysics_physics(selected, lane)


def test_mpas_step_and_old_checkpoint(tmp_path):
    cfg = config("icon_cloudice2mom")
    cfg.validate_strict()
    driver = ModelDriver(cfg, output_dir=str(tmp_path / "run"))
    driver.setup()
    tracer = driver.state.tracers[N_INACT_TRACER]
    assert tracer.units == "1/kg"
    np.testing.assert_array_equal(tracer.data, 0.0)
    driver.state = driver.state._replace(tracers={
        **driver.state.tracers,
        N_INACT_TRACER: tracer.replace(data=tracer.data + 100.0),
    })
    # A snowy column makes the dp/g budget check sensitive to the host's
    # thickness convention and the presence of the exported surface flux.
    from legoesm import constants

    state = driver.state
    snowy = state._replace(tracers={
        **state.tracers, "q_s": state.tracers["q_s"].replace(data=state.T.data * 0.0 + 1.0e-4),
    })
    bridge = make_microphysics_physics(MicrophysicsConfig(scheme="icon_cloudice2mom"),
                                       "mpas", cfg.dycore.dt)
    tendency = bridge(snowy, driver.grid, driver.sigma)
    mass = driver.sigma.layer_thickness_dp(state.p_s.data) / constants.g
    water_tendency = sum(tendency.tracer_tendencies[k].data for k in ("q_v", "q_c", "q_r", "q_i", "q_s"))
    assert np.max(tendency.precip.data) > 0.0
    np.testing.assert_allclose(np.sum(water_tendency * mass, axis=-1) + tendency.precip.data,
                               0.0, atol=1.0e-13, rtol=0)
    assert driver.run(segment_callback=lambda *_: None) == "COMPLETED"
    saved = sorted((tmp_path / "run").glob("checkpoint_day_*.npz"))[-1]
    with np.load(saved) as file:
        payload = {k: file[k] for k in file.files}
    checkpoint_tracer = payload.pop("trc_n_inact")
    assert np.isfinite(checkpoint_tracer).all()
    assert np.all((0.0 <= checkpoint_tracer) & (checkpoint_tracer < 100.0))
    driver.load_checkpoint(saved)
    np.testing.assert_array_equal(driver.state.tracers[N_INACT_TRACER].data, checkpoint_tracer)
    payload["tracer_names"] = np.asarray([n for n in payload["tracer_names"] if n != N_INACT_TRACER])
    old = saved.with_name("old.npz")
    np.savez(old, **payload)
    driver.load_checkpoint(old)
    tracer = driver.state.tracers[N_INACT_TRACER]
    assert tracer.units == "1/kg"
    np.testing.assert_array_equal(tracer.data, 0.0)


def test_nuclei_positivity_uses_conservative_number_transport():
    import jax.numpy as jnp
    from legoesm.core.conservation import apply_water_positivity

    n_inact = jnp.array([[-1.0, 2.0]])
    dp = jnp.array([[1.0, 3.0]])
    result, _ = apply_water_positivity({N_INACT_TRACER: n_inact}, None, dp,
                                       conservative=True, energy_consistent=False,
                                       area=jnp.ones(1))
    actual = result[N_INACT_TRACER]
    assert np.all(actual >= 0.0)
    np.testing.assert_allclose((actual * dp).sum(axis=1), (n_inact * dp).sum(axis=1))
    assert not np.isclose((jnp.maximum(n_inact, 0.0) * dp).sum(), (n_inact * dp).sum())


def test_scm_requires_explicit_w_and_carries_nuclei():
    import jax.numpy as jnp
    from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel
    from legoesm.atmosphere.forcing.scm.scm_forcing import SCMForcing
    from legoesm.atmosphere.physics.combined import PhysicsConfig

    cfg = PhysicsConfig(microphysics=MicrophysicsConfig(scheme="icon_cloudice2mom"))
    init = dict(physics_config=cfg, nlev=3, dt=30.0, T_profile=jnp.full(3, 285.0))
    with pytest.raises(ValueError, match="requires a resolved w profile"):
        SingleColumnModel.create(**init)
    model = SingleColumnModel.create(**init, forcing=SCMForcing(subsidence_w=lambda _: jnp.zeros(3)))
    assert model.state.tracers[N_INACT_TRACER].units == "1/kg"
    final = model.step()
    np.testing.assert_array_equal(final.tracers[N_INACT_TRACER].data, 0.0)
