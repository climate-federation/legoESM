"""Production MPAS tracer lifecycle for the option-only activated ice nuclei."""
import jax
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import IconCloudice2momConfig, MicrophysicsConfig
from legoesm.atmosphere.physics.microphysics.config import SeifertBehengConfig
from legoesm.atmosphere.physics.microphysics.integration import (
    get_microphysics_fn, make_microphysics_physics, min_tracer_slots,
)
from legoesm.core.tracers import (
    PARTICLE_LIQUID_PARENTS,
    N_INACT_SCHEMES, N_INACT_TRACER, make_full_moisture_registry, option_tracers,
)
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
from legoesm.driver.model_driver import ModelDriver
from legoesm.driver.physics_pipeline import moisture_registry_for


@pytest.fixture(autouse=True)
def _clear_jax_caches():
    """Clear caches before they can exhaust an xdist worker's memory maps."""
    jax.clear_caches()
    yield
    jax.clear_caches()


def config(scheme):
    return ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=8, vertical_coord="hybrid"),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="mpas", dt=300.0),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=1),
        days=301.0 / 86400.0, dataset="analytical", distributed=False,
        n_devices=1, turbulence="none", radiation="none", convection="none",
        microphysics=scheme, gravity_wave_drag="none", cloud_scheme="none",
        precision="fp64")


_LWF_SEEDS = {"q_g": 1e-3, "N_g": 1e5, "qgl": 2.5e-4,
              "q_h": 1e-3, "N_h": 1e5, "qhl": 5e-4}


def _seed_particle_liquid(state):
    fields = state.tracers
    return state._replace(tracers={
        **fields, **{k: fields[k].replace(data=fields[k].data.at[..., -1].set(value))
                     for k, value in _LWF_SEEDS.items()}})


def _assert_particle_liquid(tracers, *, width_rel):
    for liquid, parent in PARTICLE_LIQUID_PARENTS:
        ql, q = tracers[liquid], np.maximum(tracers[parent], 0.0)
        slack = q * (width_rel / 2.0)
        assert np.any(ql > 0.0), liquid
        assert np.all(ql >= -slack), liquid
        assert np.all(ql <= q + slack), liquid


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
    broken = saved.with_name("missing_nuclei.npz")
    np.savez(broken, **payload)
    with pytest.raises(ValueError, match="n_inact leaf and tracer_names disagree"):
        driver.load_checkpoint(broken)
    payload["tracer_names"] = np.asarray([n for n in payload["tracer_names"] if n != N_INACT_TRACER])
    old = saved.with_name("old.npz")
    np.savez(old, **payload)
    driver.load_checkpoint(old)
    tracer = driver.state.tracers[N_INACT_TRACER]
    assert tracer.units == "1/kg"
    np.testing.assert_array_equal(tracer.data, 0.0)


@pytest.mark.parametrize("variant,lwf", [("gsam_m2005", False),
                                          ("icon_2mom", False), ("icon_2mom", True)])
def test_mpas_pe_seifert_beheng_dispatch_and_restart(variant, lwf, tmp_path):
    import jax.numpy as jnp

    cfg = config("seifert_beheng")._replace(seifert_beheng_variant=variant, icon_2mom_lprogmelt=lwf)
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    extra = option_tracers(cfg)
    assert tuple(driver.state.tracers) == (
        make_full_moisture_registry().names + tuple(t.name for t in extra))
    if extra:
        micro = MicrophysicsConfig(scheme="seifert_beheng",
                                   seifert_beheng=SeifertBehengConfig(variant=variant, icon_2mom_lprogmelt=lwf))
        dt = 1.0
        seeded, water, widths = _seed_hydrostatic_closure_column(driver.state, micro)
        bridge = make_microphysics_physics(micro, "mpas", dt)
        out = bridge(seeded, driver.grid, driver.sigma)
        _assert_hydrostatic_column_water(seeded, water, widths, out, driver.sigma, dt)
    if lwf:
        driver.state = seeded
    assert driver.run(segment_callback=lambda *_: None) == "COMPLETED"
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(driver.state))
    if lwf:
        _assert_particle_liquid(
            {k: f.data for k, f in driver.state.tracers.items()},
            width_rel=driver.physics.micro_config.icon_2mom_lwf_bound_width_rel)
    if not extra:
        return

    for i, tracer in enumerate(extra, start=1):
        field = driver.state.tracers[tracer.name]
        assert np.all(np.asarray(field.data) >= 0)
        assert field.units == tracer.units
        if not lwf:
            driver.state.tracers[tracer.name] = field.replace(data=jnp.full_like(field.data, i))
    expected = driver.state
    driver.save_checkpoint(2, 0.0)
    path = tmp_path / "checkpoint_day_0000.npz"
    driver.load_checkpoint(path)
    for actual, saved in zip(jax.tree.leaves(driver.state), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(actual, saved)

    extra_names = {"qgl", "qhl"} if lwf else {t.name for t in extra}
    with np.load(path) as d:
        old = {k: d[k] for k in d.files if k.removeprefix("trc_") not in extra_names}
    old["tracer_names"] = [name for name in old["tracer_names"] if name not in extra_names]
    old_path = tmp_path / "old.npz"
    np.savez(old_path, **old)
    driver.load_checkpoint(old_path)
    for name, field in driver.state.tracers.items():
        value = 0.0 if name in extra_names else expected.tracers[name].data
        np.testing.assert_array_equal(field.data, value)
    if lwf:
        legacy = ModelDriver(cfg._replace(icon_2mom_lprogmelt=False),
                             output_dir=tmp_path / "lwf_off")
        legacy.setup()
        with pytest.raises(ValueError, match="option tracers.*qgl.*qhl"):
            legacy.load_checkpoint(path)


@pytest.mark.parametrize("scheme,variant", [
    ("seifert_beheng", "icon_2mom"),
    ("icon_cloudice2mom", "gsam_m2005"),
])
def test_mpas_checkpoint_rejects_unconfigured_option_tracers(tmp_path, scheme, variant):
    cfg = config(scheme)._replace(seifert_beheng_variant=variant)
    source = tmp_path / "source"
    writer = ModelDriver(cfg, output_dir=source)
    writer.setup()
    writer.save_checkpoint(0, 0.0)
    reader = ModelDriver(config("seifert_beheng"), output_dir=tmp_path / "target")
    reader.setup()
    with pytest.raises(ValueError, match="option tracers.*n_inact") as error:
        reader.load_checkpoint(source / "checkpoint_day_0000.npz")
    assert all(t.name in str(error.value) for t in option_tracers(cfg))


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


def test_particle_liquid_is_bounded_after_parent_borrow():
    import jax.numpy as jnp
    from legoesm.core.conservation import apply_water_positivity

    mass = jnp.array([[1.0, 3.0]])
    parent = jnp.array([[-1e-4, 2e-4]])
    liquid = jnp.array([[0.0, 2e-4]])
    tracers = {"q_g": parent, "qgl": liquid, "q_h": parent, "qhl": liquid}

    @jax.jit
    def fix(values):
        return apply_water_positivity(
            values, None, mass, conservative=True, energy_consistent=False, area=None, width_rel=0.0)[0]

    fixed = fix(tracers)
    for subset, total in PARTICLE_LIQUID_PARENTS:
        assert np.all(fixed[total] >= 0)
        np.testing.assert_array_equal(fixed[subset], fixed[total])
        np.testing.assert_allclose(jnp.sum(fixed[total] * mass), jnp.sum(parent * mass),
                                   rtol=1e-12, atol=0.0)
        assert np.any(fixed[subset] < liquid)


@pytest.mark.parametrize("scheme,variant", [
    ("icon_cloudice", "escomp"), ("icon_cloudice2mom", "escomp"),
    ("kessler", "icon"),
])
def test_scm_icon_stage5(scheme, variant):
    import jax.numpy as jnp
    from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel
    from legoesm.atmosphere.forcing.scm.scm_forcing import SCMForcing
    from legoesm.atmosphere.physics.combined import PhysicsConfig

    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig

    cfg = PhysicsConfig(microphysics=MicrophysicsConfig(
        scheme=scheme, kessler=KesslerConfig(variant=variant)))
    init = dict(physics_config=cfg, nlev=3, dt=30.0, T_profile=jnp.full(3, 285.0))
    if scheme in N_INACT_SCHEMES:
        with pytest.raises(ValueError, match="requires a resolved w profile"):
            SingleColumnModel.create(**init)
    model = SingleColumnModel.create(
        **init, forcing=SCMForcing(subsidence_w=lambda _: jnp.zeros(3)))
    final = model.step()
    assert np.isfinite(final.T.data).all()
    if scheme in N_INACT_SCHEMES:
        assert final.tracers[N_INACT_TRACER].units == "1/kg"
        np.testing.assert_array_equal(final.tracers[N_INACT_TRACER].data, 0.0)
    else:
        assert N_INACT_TRACER not in final.tracers


@pytest.mark.parametrize("scheme,variant,lwf", [
    ("seifert_beheng", "gsam_m2005", False),
    ("seifert_beheng", "icon_2mom", False),
    ("seifert_beheng", "icon_2mom", True),
    ("icon_cloudice2mom", "gsam_m2005", False),
])
@pytest.mark.usefixtures("float64")
def test_scm_public_option_dispatch_and_subsidence(scheme, variant, lwf):
    import jax.numpy as jnp
    from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel
    from legoesm.atmosphere.forcing.scm.scm_forcing import SCMForcing, compute_forcing_tendencies
    from legoesm.atmosphere.physics.combined import PhysicsConfig

    cfg = MicrophysicsConfig(scheme=scheme,
                             seifert_beheng=SeifertBehengConfig(variant=variant, icon_2mom_lprogmelt=lwf))
    extra = option_tracers(cfg)
    subsidence = jnp.full(3, -0.01)
    forcing = SCMForcing(subsidence_w=lambda _: subsidence)
    model = SingleColumnModel.create(
        physics_config=PhysicsConfig(microphysics=cfg), nlev=3, dt=30.0,
        T_profile=jnp.full(3, 285.0), forcing=forcing)
    assert tuple(model.state.tracers) == (
        make_full_moisture_registry().names + tuple(t.name for t in extra))
    for t in extra:
        assert model.state.tracers[t.name].units == t.units
    if extra:
        nuclei = model.state.tracers[N_INACT_TRACER]
        model.state.tracers[N_INACT_TRACER] = nuclei.replace(
            data=nuclei.data.at[..., 0].set(100.0))

    if lwf:
        model.state = _seed_particle_liquid(model.state)
        seeded = model.state._replace(tracers={
            k: f.replace(data=jnp.flip(f.data, axis=-1)) for k, f in model.state.tracers.items()})
        forced = compute_forcing_tendencies(
            seeded, model.sigma_coord, forcing, 0.0, option_tracers=extra)
        for liquid, _ in PARTICLE_LIQUID_PARENTS:
            assert np.all(forced.tracer_tendencies[liquid].data[..., 1] > 0.0)
    final = model.step()
    final = model.step()
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(final))
    if lwf:
        _assert_particle_liquid(
            {k: f.data for k, f in final.tracers.items()},
            width_rel=cfg.seifert_beheng.icon_2mom_lwf_bound_width_rel)
    for t in extra:
        assert np.all(np.asarray(final.tracers[t.name].data) >= 0)
    if extra:
        assert np.all(np.asarray(final.tracers[N_INACT_TRACER].data[..., 1]) > 0)


def _seed_hydrostatic_closure_column(state, micro):
    from legoesm.atmosphere.physics.microphysics import _icon_2mom as icon

    fields = dict(state.tracers)
    fields["q_r"] = fields["q_r"].replace(data=fields["q_r"].data.at[..., -1].set(1e-3))
    fields["N_r"] = fields["N_r"].replace(data=fields["N_r"].data.at[..., -1].set(1e5))
    water = ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g")
    widths = None
    if "q_h" in fields:
        widths = icon.icon_2mom_widths(micro.seifert_beheng.icon_2mom)
        hail = fields["q_h"].data.at[..., -1].set(1e-3)
        fields["q_h"] = fields["q_h"].replace(data=hail.at[..., -2].set(widths["presence_width"] / 3))
        fields["N_h"] = fields["N_h"].replace(data=fields["N_h"].data.at[..., -1].set(1e5))
        water += ("q_h",)
    state = state._replace(tracers=fields)
    if micro.seifert_beheng.icon_2mom_lprogmelt:
        state = _seed_particle_liquid(state)
        widths = None  # RL8 restores positive trace condensate.
    return state, water, widths


def _assert_hydrostatic_column_water(state, water, widths, out, coord, dt):
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.atmosphere.physics.microphysics import _icon_2mom as icon

    fields = state.tracers
    mass = coord.layer_thickness_dp(state.p_s.data) / constants.g
    before = jnp.sum(sum(fields[k].data for k in water) * mass, axis=-1)
    entry_delta = jnp.zeros_like(before)
    if widths is not None:
        entry_delta = jnp.sum(sum(
            icon._entry_clip(icon.Switches(widths), fields[k].data) - fields[k].data
            for k in water[2:]) * mass, axis=-1)
        assert np.all(np.abs(entry_delta) > 1e-12 * before)
    change = dt * jnp.sum(sum(out.tracer_tendencies[k].data for k in water) * mass, axis=-1)
    assert np.all(out.precip.data > 0)
    assert np.all(np.abs(change + dt * out.precip.data - entry_delta)
                  <= 1e-12 * (before + entry_delta))


@pytest.mark.parametrize("scheme,variant,lwf", [
    ("seifert_beheng", "icon_2mom", False),
    ("seifert_beheng", "icon_2mom", True),
    ("icon_cloudice2mom", "gsam_m2005", False),
])
@pytest.mark.usefixtures("float64")
def test_scm_option_kernel_closes_host_column_water(scheme, variant, lwf):
    import jax.numpy as jnp
    from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel, with_prescribed_w
    from legoesm.atmosphere.forcing.scm.scm_forcing import SCMForcing
    from legoesm.atmosphere.physics.combined import PhysicsConfig

    cfg = MicrophysicsConfig(scheme=scheme,
                             seifert_beheng=SeifertBehengConfig(variant=variant, icon_2mom_lprogmelt=lwf))
    dt = 1.0
    forcing = SCMForcing(subsidence_w=lambda _: jnp.full(3, -0.01))
    model = SingleColumnModel.create(
        physics_config=PhysicsConfig(microphysics=cfg), nlev=3, dt=dt,
        T_profile=jnp.full(3, 285.0), q_v_profile=jnp.array([0.0, 0.0, 0.012]),
        forcing=forcing)
    state, water, widths = _seed_hydrostatic_closure_column(model.state, cfg)
    phys = with_prescribed_w(model.phys_state, forcing, 0.0, state)
    bridge = make_microphysics_physics(cfg, dt=dt)
    out = bridge(state, model.grid, model.sigma_coord, phys_state=phys)
    _assert_hydrostatic_column_water(state, water, widths, out, model.sigma_coord, dt)


@pytest.mark.parametrize("scheme,variant", [("icon_cloudice", "escomp"), ("kessler", "icon")])
def test_mpas_icon_stage5(scheme, variant, tmp_path):
    cfg = config(scheme)._replace(kessler_variant=variant)
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    assert driver.run(segment_callback=lambda *_: None) == "COMPLETED"
    assert N_INACT_TRACER not in driver.state.tracers
    assert np.isfinite(driver.state.T.data).all()


@pytest.mark.parametrize("dycore", ["spectral", "speedy"])
@pytest.mark.parametrize("scheme,variant", [
    ("icon_graupel", "escomp"), ("icon_cloudice", "escomp"),
    ("icon_cloudice2mom", "escomp"), ("kessler", "icon"),
])
def test_spectral_icon_stage5(dycore, scheme, variant, tmp_path):
    import jax.numpy as jnp

    cfg = config(scheme)._replace(
        grid=GridConfig(grid_type="gaussian", resolution=30 if dycore == "speedy" else 8,
                        nlev=8, vertical_coord="speedy" if dycore == "speedy" else "sigma"),
        dycore=DycoreConfig(model_type="hydrostatic", discretization=dycore,
                            dt=300.0, fix_mass=False, energy_fixer=False),
        kessler_variant=variant,
    )
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    assert (N_INACT_TRACER in driver.state.tracers) == (scheme in N_INACT_SCHEMES)
    if scheme in N_INACT_SCHEMES:
        n = driver.state.tracers[N_INACT_TRACER]
        assert n.units == "1/kg"
        driver.state = driver.state._replace(tracers={
            **driver.state.tracers,
            N_INACT_TRACER: n.replace(data=jnp.full_like(n.data, 100.0)),
        })
    assert driver.run() == "COMPLETED"
    assert np.isfinite(driver.state.T_hat.data).all()
    if scheme not in N_INACT_SCHEMES:
        return
    n = driver.state.tracers[N_INACT_TRACER]
    assert np.all((0.0 <= n.data) & (n.data < 100.0))
    saved = next(tmp_path.glob("checkpoint_day_*.npz"))
    with np.load(saved) as data:
        payload = {key: data[key] for key in data.files}
    driver.load_checkpoint(saved)
    np.testing.assert_array_equal(driver.state.tracers[N_INACT_TRACER].data, n.data)
    broken = tmp_path / "missing_nuclei.npz"
    np.savez(broken, **{key: value for key, value in payload.items() if key != "trc_n_inact"})
    with pytest.raises(ValueError, match="n_inact leaf and tracer_names disagree"):
        driver.load_checkpoint(broken)
    old = tmp_path / "old.npz"
    payload["tracer_names"] = [name for name in payload["tracer_names"] if name != N_INACT_TRACER]
    np.savez(old, **{key: value for key, value in payload.items() if not key.endswith(N_INACT_TRACER)})
    driver.load_checkpoint(old)
    np.testing.assert_array_equal(driver.state.tracers[N_INACT_TRACER].data, 0.0)


@pytest.mark.parametrize("vertical_coord", ["sigma", "hybrid"])
@pytest.mark.parametrize("column_lane", [False, True], ids=["grid", "columns"])
@pytest.mark.parametrize("scheme,variant,lwf", [
    ("seifert_beheng", "gsam_m2005", False),
    ("icon_cloudice2mom", "gsam_m2005", False),
    ("seifert_beheng", "icon_2mom", False),
    ("seifert_beheng", "icon_2mom", True),
])
def test_spectral_pe_option_run_and_restart(scheme, variant, lwf, vertical_coord, column_lane, tmp_path):
    import jax.numpy as jnp

    cfg = config(scheme)._replace(
        grid=GridConfig(grid_type="gaussian", resolution=8, nlev=8, vertical_coord=vertical_coord),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="spectral",
                            dt=300.0, fix_mass=False, energy_fixer=False,
                            column_lane=column_lane),
        seifert_beheng_variant=variant, icon_2mom_lprogmelt=lwf)
    cfg.validate_strict()
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    extra = option_tracers(cfg)
    assert tuple(driver.state.tracers) == (
        make_full_moisture_registry().names + tuple(t.name for t in extra))
    for tracer in extra:
        field = driver.state.tracers[tracer.name]
        assert field.units == tracer.units
        if tracer.name == "n_inact":
            driver.state.tracers[tracer.name] = field.replace(
                data=jnp.full_like(field.data, 100.0))
    if lwf:
        driver.state = _seed_particle_liquid(driver.state)
    run_kwargs = {"segment_callback": lambda *_: None} if column_lane else {}
    assert driver.run(**run_kwargs) == "COMPLETED"
    saved_state = driver.state
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(saved_state))
    for tracer in extra:
        assert np.all(np.asarray(saved_state.tracers[tracer.name].data) >= 0)

    if lwf:
        _assert_particle_liquid(
            {k: f.data for k, f in saved_state.tracers.items()},
            width_rel=driver.physics.micro_config.icon_2mom_lwf_bound_width_rel)
    path = next(tmp_path.glob("checkpoint_day_*.npz"))
    driver.load_checkpoint(path)
    if column_lane:
        for name in saved_state.tracers:
            np.testing.assert_array_equal(
                driver.state.tracers[name].data, saved_state.tracers[name].data)
        native = driver.model.to_bundle(saved_state)
        for a, b in zip(jax.tree.leaves(driver.state.native), jax.tree.leaves(native)):
            np.testing.assert_array_equal(a, b)
    else:
        for a, b in zip(jax.tree.leaves(driver.state), jax.tree.leaves(saved_state)):
            np.testing.assert_array_equal(a, b)
    if extra:
        extra_names = {"qgl", "qhl"} if lwf else {t.name for t in extra}
        with np.load(path) as d:
            old = {k: d[k] for k in d.files if k.removeprefix("trc_") not in extra_names}
        if column_lane:
            names = old["spectralcol_tracer_names"]
            leaves = [(name, old.pop(f"spectralcol_q_{i}")) for i, name in enumerate(names)]
            kept = [(name, value) for name, value in leaves if name not in extra_names]
            old["spectralcol_tracer_names"] = [name for name, _ in kept]
            old.update({f"spectralcol_q_{i}": value for i, (_, value) in enumerate(kept)})
        else:
            old["tracer_names"] = [name for name in old["tracer_names"] if name not in extra_names]
        old_path = tmp_path / "old.npz"
        np.savez(old_path, **old)
        driver.load_checkpoint(old_path)
        for name, field in driver.state.tracers.items():
            expected = 0.0 if name in extra_names else saved_state.tracers[name].data
            np.testing.assert_array_equal(field.data, expected)
    if lwf:
        legacy = ModelDriver(cfg._replace(icon_2mom_lprogmelt=False),
                             output_dir=tmp_path / "lwf_off")
        legacy.setup()
        with pytest.raises(ValueError, match="option tracers.*qgl.*qhl"):
            legacy.load_checkpoint(path)


@pytest.mark.parametrize("scheme,variant,lwf", [
    ("icon_cloudice2mom", "gsam_m2005", False),
    ("seifert_beheng", "icon_2mom", False),
    ("seifert_beheng", "icon_2mom", True),
])
def test_spectral_hybrid_adapter_uses_native_full_level_omega(scheme, variant, lwf, monkeypatch, tmp_path):
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        spectral_host_omega, spectral_pe_to_grid,
    )
    from legoesm.atmosphere.physics.microphysics import integration
    from legoesm.atmosphere.physics.microphysics import _icon_2mom as icon
    from legoesm.grids.gaussian import sh_analysis_3d
    from legoesm import constants

    exp = config(scheme)._replace(
        grid=GridConfig(grid_type="gaussian", resolution=8, nlev=8, vertical_coord="hybrid"),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="spectral",
                            dt=300.0, fix_mass=False, energy_fixer=False),
        seifert_beheng_variant=variant, icon_2mom_lprogmelt=lwf)
    driver = ModelDriver(exp, output_dir=tmp_path)
    driver.setup()
    cfg = MicrophysicsConfig(scheme=scheme, seifert_beheng=SeifertBehengConfig(
        variant=variant, icon_2mom_lprogmelt=lwf))
    grid, coord = driver.grid, driver.sigma
    state = driver.state
    q = {name: field.data for name, field in state.tracers.items()}
    q["q_r"] = q["q_r"].at[..., -1].set(1e-3)
    q["N_r"] = q["N_r"].at[..., -1].set(1e5)
    q["n_inact"] = jnp.full_like(q["n_inact"], 100.0)
    water = ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g")
    if variant == "icon_2mom":
        widths = icon.icon_2mom_widths(cfg.seifert_beheng.icon_2mom)
        q["q_h"] = q["q_h"].at[..., -1].set(1e-3)
        q["q_h"] = q["q_h"].at[..., -2].set(widths["presence_width"] / 3)
        q["N_h"] = q["N_h"].at[..., -1].set(1e5)
        water += ("q_h",)
    if lwf:
        for k, value in _LWF_SEEDS.items():
            q[k] = q[k].at[..., -1].set(value)
    divergence = 1e-6 * jnp.sin(grid.lat2d)[..., None] * coord.sigma_full
    state = state._replace(
        div_hat=state.div_hat.replace(data=sh_analysis_3d(grid, divergence)),
        tracers={name: f.replace(data=q[name]) for name, f in state.tracers.items()})
    fields = spectral_pe_to_grid(state, grid, coord)
    omega = spectral_host_omega(state, grid, coord, fields)
    assert omega.shape == fields["T"].shape
    assert np.any(np.asarray(omega) != 0)
    _, kernel, kernel_cfg = get_microphysics_fn(cfg)
    calls = []

    def record(T_col, q_v, hyd, p_full, p_half, rho, dz, dt, cfg, **kw):
        w = integration.diagnose_grid_w_from_omega(
            omega.reshape(T_col.shape), T_col, p_full, q_v)
        if variant == "icon_2mom":
            np.testing.assert_array_equal(kw["w_half"][:, 1:-1], (w[:, :-1] + w[:, 1:]) / 2)
            np.testing.assert_array_equal(kw["w_half"][:, [0, -1]], 0)
            np.testing.assert_array_equal(kw["z_half"][:, -1],
                                          fields["phis"].reshape(-1) / constants.g)
            np.testing.assert_allclose(-jnp.diff(kw["z_half"], axis=-1), dz, rtol=1e-12)
        else:
            np.testing.assert_array_equal(kw["w"], w)
        calls.append(rho * dz)
        return kernel(T_col, q_v, hyd, p_full, p_half, rho, dz, dt, cfg, **kw)

    monkeypatch.setattr(integration, "_get_microphysics_fn",
                        lambda _: (scheme, record, kernel_cfg))
    dt = 1.0
    bridge = make_microphysics_physics(cfg, model_type="spectral_pe", dt=dt)
    tendency, (precip, _) = bridge(state, grid, coord, grid_fields=fields, return_sfc_precip=True)
    mass, = calls
    before = jnp.sum(sum(q[k] for k in water).reshape(mass.shape) * mass, axis=-1)
    entry_delta = jnp.zeros_like(before)
    if variant == "icon_2mom" and not lwf:
        entry_delta = jnp.sum(sum(
            icon._entry_clip(icon.Switches(widths), q[k]) - q[k]
            for k in water[2:]).reshape(mass.shape) * mass, axis=-1)
        assert np.all(np.abs(entry_delta) > 1e-12 * before)
    change = dt * jnp.sum(sum(tendency.tracers[k].data for k in water).reshape(mass.shape)
                          * mass, axis=-1)
    assert np.all(precip > 0)
    assert np.all(np.abs(change + dt * precip.reshape(-1) - entry_delta)
                  <= 1e-12 * (before + entry_delta))
    if lwf:
        _assert_particle_liquid({
            name: value + dt * tendency.tracers[name].data for name, value in q.items()},
            width_rel=0.0)


@pytest.mark.parametrize("vertical_coord,scheme,variant,lwf", [
    ("sigma", "seifert_beheng", "icon_2mom", False),
    ("sigma", "seifert_beheng", "icon_2mom", True),
    ("sigma", "icon_cloudice2mom", "gsam_m2005", False),
    ("hybrid", "seifert_beheng", "icon_2mom", False),
    ("hybrid", "seifert_beheng", "icon_2mom", True),
    ("hybrid", "icon_cloudice2mom", "gsam_m2005", False),
    ("hybrid", "thompson", "gsam_m2005", False),
])
@pytest.mark.parametrize("grid_type", ["cubed_sphere", "latlon"])
@pytest.mark.usefixtures("float64")
def test_gridpoint_option_column_closure(grid_type, scheme, variant, lwf, vertical_coord):
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.atmosphere.physics.microphysics import _icon_2mom as icon
    from legoesm.driver.physics_pipeline import build_physics_pipeline
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate, standard_hybrid_levels

    cfg = config(scheme)._replace(seifert_beheng_variant=variant, icon_2mom_lprogmelt=lwf)
    grid = create_cubed_sphere(4) if grid_type == "cubed_sphere" else create_latlon_grid(4, 8)
    sigma = (standard_hybrid_levels(5) if vertical_coord == "hybrid"
             else create_sigma_coordinate(5))
    pipeline = build_physics_pipeline(grid, sigma, cfg)
    ps = jnp.full(grid.grid_lat.shape, constants.p_ref, dtype=jnp.float64)
    zeros = jnp.zeros_like(ps)
    T = jnp.full((*ps.shape, sigma.n_levels), 285.0, dtype=ps.dtype)
    z = jnp.zeros_like(T)
    q = {"q_v": z.at[..., -1].set(0.012), "q_c": z, "q_r": z.at[..., -1].set(1e-3),
         "q_i": z, "q_s": z, "q_g": z, "N_c": z, "N_r": z.at[..., -1].set(1e5), "N_i": z}
    options = {t.name: z for t in option_tracers(cfg)}
    water_names = ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g")
    dt = 1.0
    dp_g = sigma.layer_thickness_dp(ps) / constants.g
    switches = None
    if "q_h" in options:
        widths = icon.icon_2mom_widths(pipeline.micro_config.icon_2mom)
        switches = icon.Switches(widths)
        options["q_h"] = z.at[..., -1].set(1e-3).at[..., -2].set(widths["presence_width"] / 3)
        options["N_h"] = z.at[..., -1].set(1e5)
        water_names += ("q_h",)

    if lwf:
        for k, value in _LWF_SEEDS.items():
            (q if k in q else options)[k] = (q if k in q else options)[k].at[..., -1].set(value)

    def step(**extra):
        return pipeline.physics_step_no_rad(
            T, ps, q["q_v"], q["q_c"], q["q_r"], zeros, z, z,
            T[..., -1], zeros, grid.grid_lat, dt, z, zeros, zeros, zeros, zeros, zeros,
            phis=zeros, option_moisture=options, sfc_evap_override=zeros,
            sfc_shflx_override=zeros, sfc_lhflx_override=zeros,
            **{k: q[k] for k in tuple(q)[3:]}, **extra)

    inputs = {}
    if vertical_coord == "hybrid":
        omega = jnp.broadcast_to(-sigma.sigma_full, T.shape)
        if scheme == "thompson":
            with pytest.raises(ValueError, match="PURE-sigma.*hybrid"):
                step(host_omega=omega)
            return
        with pytest.raises(ValueError, match="native pressure velocity"):
            step()
        # Exercise the full-level Pa/s hand-off independently of dycore dispatch.
        from legoesm.atmosphere.physics._shared import diagnose_grid_w_from_omega

        inputs["host_omega"] = omega
        kernel = pipeline.micro_fn

        def check_w(T, q_v, hydrometeors, p_full, p_half, rho, dz, dt, config, **kwargs):
            w = diagnose_grid_w_from_omega(omega.reshape(T.shape), T, p_full, q_v)
            assert np.all(w > 0)
            if switches is None:
                np.testing.assert_array_equal(kwargs["w"], w)
            else:
                np.testing.assert_array_equal(kwargs["w_half"][:, 1:-1],
                                              (w[:, :-1] + w[:, 1:]) / 2)
                np.testing.assert_array_equal(kwargs["w_half"][:, [0, -1]], 0)
                np.testing.assert_array_equal(kwargs["z_half"][:, -1], 0)
                np.testing.assert_allclose(-jnp.diff(kwargs["z_half"], axis=-1), dz, rtol=1e-12)
            return kernel(T, q_v, hydrometeors, p_full, p_half, rho, dz, dt, config, **kwargs)

        pipeline.micro_fn = check_w

    for i in range(2):
        out = step(**inputs)
        assert set(out.option_tendencies) == set(options)
        water = {**q, **options}
        rates = {k: (out.option_tendencies[k] if k in options else getattr(out, f"d{k}_dt"))
                 for k in water_names}
        before = jnp.sum(sum(water[n] for n in water_names) * dp_g, axis=-1)
        delta = jnp.zeros_like(before)
        if switches is not None and not lwf:
            delta = jnp.sum(sum(icon._entry_clip(switches, water[n]) - water[n]
                               for n in water_names[2:]) * dp_g, axis=-1)
            if i == 0:
                assert np.all(np.abs(delta) > 1e-12 * before)
        change = dt * jnp.sum(sum(rates.values()) * dp_g, axis=-1)
        assert np.all(out.precip > 0)
        assert np.all(np.abs(change + dt * out.precip - delta) <= 1e-12 * (before + delta))
        T += dt * out.dT_dt
        q = {k: v + dt * getattr(out, f"d{k}_dt") for k, v in q.items()}
        options = {k: v + dt * out.option_tendencies[k] for k, v in options.items()}
        assert np.all(np.isfinite(T))
        for value in options.values():
            assert np.all(np.isfinite(value) & (value >= 0))
    if lwf:
        _assert_particle_liquid({**q, **options}, width_rel=0.0)



def _audit_option_column_water(kernel, completed, entry_clips=None):
    import jax
    import jax.numpy as jnp
    from legoesm.atmosphere.physics.microphysics import _icon_2mom as icon

    def check(before, entry_delta, change, precip):
        residual = np.abs(change + precip - entry_delta)
        assert np.all(residual <= 1e-12 * (before + entry_delta)), (
            f"column water residual {np.max(residual):.8e} kg/m2 after entry cleanup "
            f"of up to {np.max(np.abs(entry_delta)):.8e} kg/m2")
        completed.append(bool(np.any(precip > 0)))
        if entry_clips is not None:
            entry_clips.append(bool(np.any(np.abs(entry_delta) > 1e-12 * before)))

    def audited(T, q_v, hydrometeors, p_full, p_half, rho, dz, dt, config, **kwargs):
        out = kernel(T, q_v, hydrometeors, p_full, p_half, rho, dz, dt, config, **kwargs)
        names = ("q_c", "q_r", "q_i", "q_s", "q_g")
        if hydrometeors.q_h is not None:
            names += ("q_h",)
        condensates = tuple(getattr(hydrometeors, n) for n in names)
        weight = rho * dz
        before = jnp.sum((q_v + sum(condensates)) * weight, axis=-1)
        entry_delta = jnp.zeros_like(before)
        if hydrometeors.q_h is not None:
            if config.icon_2mom_lprogmelt:
                # RL8 restores positive trace condensate and retains ICON's
                # entry cleanup of negative precipitating species.
                entry_delta = jnp.sum(sum(jnp.maximum(-q, 0.0)
                                          for q in condensates[1:]) * weight, axis=-1)
            else:
                switches = icon.Switches(icon.icon_2mom_widths(config.icon_2mom))
                entry_delta = jnp.sum(sum(icon._entry_clip(switches, q) - q
                                          for q in condensates[1:]) * weight, axis=-1)
        rates = out.dq_v_dt + sum(getattr(out, f"d{n}_dt") for n in names)
        change = dt * jnp.sum(rates * weight, axis=-1)
        jax.debug.callback(check, before, entry_delta, change, dt * out.precipitation,
                           partitioned=True)
        return out

    return audited


def _s7b_driver_config(lane, scheme, variant):
    duo = lane.startswith("fv3")
    column = lane.endswith("column")
    spmd = lane.startswith("spmd")
    dt = 300.0
    cfg = config(scheme)
    return cfg._replace(
        grid=cfg.grid._replace(grid_type="cubed_sphere" if duo else "latlon",
                               resolution=12 if duo else 8 if spmd else 4, nlev=5,
                               vertical_coord=("sigma" if lane in ("per-step", "compiled")
                                               else cfg.grid.vertical_coord)),
        dycore=cfg.dycore._replace(
            discretization="fv3_duo" if duo else "latlon_cgrid",
            column_lane=column, energy_fixer=False, dt=dt,
            vertical_form="sb81_theta" if lane == "sb81-column" else "auto"),
        output=cfg.output._replace(checkpoint_days=0 if spmd else dt / 86400.0),
        days=2 * dt / 86400.0, seifert_beheng_variant=variant,
        enable_latlon_spmd=spmd, latlon_spmd_compiled_segments=lane == "spmd-compiled-hybrid",
        n_devices="auto" if duo else 2 if spmd else cfg.n_devices)


@pytest.mark.parametrize("scheme,variant", [
    ("seifert_beheng", "icon_2mom"),
    ("icon_cloudice2mom", "gsam_m2005"),
])
def test_fv3_duo_option_uses_post_remap_full_level_omega(scheme, variant, tmp_path, monkeypatch):
    import jax.numpy as jnp
    from legoesm.atmosphere.physics._shared import diagnose_grid_w_from_omega
    from legoesm.atmosphere.physics.microphysics import integration

    cfg = _s7b_driver_config("fv3-column", scheme, variant)
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    bundle = driver.state.native
    # A vertically varying post-remap field detects the old half-level shift.
    omega = -jnp.arange(1, cfg.grid.nlev + 1, dtype=bundle["omga"].dtype)
    bundle = {**bundle, "omga": jnp.broadcast_to(omega, bundle["omga"].shape)}

    micro_cfg = MicrophysicsConfig(scheme=scheme,
                                   seifert_beheng=SeifertBehengConfig(variant=variant))
    _, kernel, kernel_cfg = get_microphysics_fn(micro_cfg)
    checked = []

    def check_w(T, q_v, hydrometeors, p_full, p_half, rho, dz, dt, config, **kwargs):
        w = diagnose_grid_w_from_omega(jnp.broadcast_to(omega, T.shape), T, p_full, q_v)
        if variant == "icon_2mom":
            np.testing.assert_array_equal(kwargs["w_half"][:, 1:-1],
                                          (w[:, :-1] + w[:, 1:]) / 2)
            np.testing.assert_array_equal(kwargs["w_half"][:, [0, -1]], 0)
        else:
            np.testing.assert_array_equal(kwargs["w"], w)
        checked.append(True)
        return kernel(T, q_v, hydrometeors, p_full, p_half, rho, dz, dt, config, **kwargs)

    monkeypatch.setattr(integration, "_get_microphysics_fn",
                        lambda _: (scheme, check_w, kernel_cfg))
    micro = make_microphysics_physics(micro_cfg, "hydrostatic", dt=cfg.dycore.dt)
    with jax.disable_jit():
        driver.model.apply_column_physics(bundle, cfg.dycore.dt, micro)
    assert checked


@pytest.mark.parametrize("scheme,variant,lwf", [
    ("seifert_beheng", "icon_2mom", False),
    ("seifert_beheng", "icon_2mom", True),
    ("icon_cloudice2mom", "gsam_m2005", False),
])
@pytest.mark.parametrize("lane", [
    "fv3-closed", "fv3-column", "sb81-column", "as83-column", "per-step", "compiled",
    "per-step-hybrid", "compiled-hybrid",
    "spmd-step-hybrid", "spmd-compiled-hybrid",
])
def test_remaining_option_lanes(lane, scheme, variant, lwf, tmp_path, monkeypatch):
    import jax
    import jax.numpy as jnp

    spmd = lane.startswith("spmd")
    if spmd and jax.local_device_count() < 2:
        pytest.skip("needs two devices for lat-band SPMD")
    cfg = _s7b_driver_config(lane, scheme, variant)._replace(icon_2mom_lprogmelt=lwf)
    opts = tuple(t.name for t in option_tracers(cfg))
    driver = ModelDriver(cfg, output_dir=str(tmp_path / "run"))
    legacy = ModelDriver(
        cfg._replace(microphysics="seifert_beheng", seifert_beheng_variant="gsam_m2005", icon_2mom_lprogmelt=False),
        output_dir=str(tmp_path / "legacy"))
    assert legacy.tracer_registry.names == make_full_moisture_registry().names
    assert driver.tracer_registry.names == legacy.tracer_registry.names + opts
    completed = []
    entry_clips = [] if lane.endswith("-hybrid") and "q_h" in opts and not lwf else None
    if spmd:
        from importlib import import_module
        from legoesm.driver.kernel_registry import MICROPHYSICS_REGISTRY

        module, attr = MICROPHYSICS_REGISTRY[scheme]
        module = import_module(module)
        monkeypatch.setattr(module, attr, _audit_option_column_water(
            getattr(module, attr), completed, entry_clips))
    elif lane.startswith("fv3") or lane.endswith("column"):
        from legoesm.atmosphere.physics.microphysics import integration
        attr = f"{scheme}_microphysics"
        monkeypatch.setattr(integration, attr, _audit_option_column_water(
            getattr(integration, attr), completed))
    driver.setup()
    if not (spmd or lane.startswith("fv3") or lane.endswith("column")):
        driver.physics.micro_fn = _audit_option_column_water(
            driver.physics.micro_fn, completed, entry_clips)

    seeds = {"q_r": 1e-3, "N_r": 1e5, "n_inact": 1e5}
    if lwf:
        seeds.update(_LWF_SEEDS)
    if lane == "fv3-closed":
        fresh = driver._fv3_duo_fresh_ic

        def seeded_bundle():
            bundle = fresh()
            for k, value in seeds.items():
                i = driver.tracer_registry.index(k)
                bundle["q"][i] = bundle["q"][i].at[..., -1].set(value)
            return bundle

        monkeypatch.setattr(driver, "_fv3_duo_fresh_ic", seeded_bundle)
    elif lane.endswith("column"):
        fields = driver.state.tracers
        driver.state = driver.state._replace(tracers={
            **fields, **{k: fields[k].replace(data=fields[k].data.at[..., -1].set(value))
                         for k, value in seeds.items()}})
    else:
        driver.tracers.update({k: driver.tracers[k].at[..., -1].set(value)
                               for k, value in seeds.items()})
        if entry_clips is not None:
            from legoesm.atmosphere.physics.microphysics import _icon_2mom as icon
            widths = icon.icon_2mom_widths(driver.physics.micro_config.icon_2mom)
            driver.tracers["q_h"] = driver.tracers["q_h"].at[..., -2].set(
                widths["presence_width"] / 3)
    assert driver.run(compiled=not lane.startswith("per-step")) == "COMPLETED"
    jax.effects_barrier()
    assert any(completed)
    if entry_clips is not None:
        assert any(entry_clips)
    if lane == "fv3-closed":
        final = dict(zip(driver.tracer_registry.names, driver.state["q"], strict=True))
    elif lane.endswith("column"):
        final = {k: v.data for k, v in driver.state.tracers.items()}
    else:
        final = driver.tracers
    if lwf:
        bound_width = driver.physics.micro_config.icon_2mom_lwf_bound_width_rel
        if lane == "fv3-closed":
            ng, n = driver.model.grid.ng, driver.model.grid.n
            _assert_particle_liquid({k: v[:, ng:ng+n, ng:ng+n, :] for k, v in final.items()},
                                    width_rel=bound_width)
        else:
            _assert_particle_liquid(final, width_rel=bound_width)
    for name in opts:
        assert np.all(np.isfinite(final[name]))
        # FV3 halo values are interpolation workspaces. Positivity is a
        # property of the transported cell averages in the compute window.
        cells = final[name]
        if lane == "fv3-closed":
            ng, n = driver.model.grid.ng, driver.model.grid.n
            cells = cells[:, ng:ng + n, ng:ng + n, :]
        assert np.all(np.asarray(cells) >= 0)
    assert np.any(np.asarray(final["n_inact"]) > 0)
    assert all(np.isfinite(array).all() for array in jax.tree.leaves(driver.state))

    if spmd:
        return  # This lane has no checkpoint writer.

    checkpoints = sorted(p for p in (tmp_path / "run").glob("*.npz")
                         if p.name.startswith(("checkpoint_", "fv3duo_ckpt_")))
    assert checkpoints
    resumed = ModelDriver(cfg, output_dir=str(tmp_path / "resume"))
    resumed.setup()
    resumed.load_checkpoint(checkpoints[-1])
    if lane == "fv3-closed":
        restored = dict(zip(driver.tracer_registry.names, resumed._fv3_duo_restart_bundle["q"], strict=True))
        for a, b in zip(jax.tree.leaves(driver.state), jax.tree.leaves(resumed._fv3_duo_restart_bundle), strict=True):
            np.testing.assert_array_equal(a, b)
    elif lane.endswith("column"):
        restored = {k: v.data for k, v in resumed.state.tracers.items()}
    else:
        restored = resumed.tracers
    assert set(final) == set(restored)
    for name in final:
        np.testing.assert_array_equal(final[name], restored[name])
    if lane != "fv3-closed":
        started, loaded = driver.cell_centre_state(), resumed.cell_centre_state()
        for name in ("T", "p_s", "phis", "u", "v"):
            np.testing.assert_array_equal(getattr(started, name).data, getattr(loaded, name).data)

    missing_names = ("qgl", "qhl") if lwf else opts
    with np.load(checkpoints[-1]) as data:
        old = {k: data[k] for k in data.files
               if k.removeprefix("carry_dmtr_").removeprefix("trc_") not in missing_names}
    if "tracer_names" in old:
        old["tracer_names"] = np.asarray([n for n in old["tracer_names"] if n not in missing_names])
    table_key = ("fv3duo_tracer_names" if lane.startswith("fv3") else
                 "latloncol_tracer_names" if lane.endswith("column") else None)
    if table_key is not None:
        leaf_prefix = "q_" if lane.startswith("fv3") else "latloncol_q_"
        names = old[table_key]
        kept = [(name, old.pop(f"{leaf_prefix}{i}")) for i, name in enumerate(names)]
        kept = [(name, value) for name, value in kept if name not in missing_names]
        old[table_key] = np.asarray([n for n, _ in kept])
        old.update({f"{leaf_prefix}{i}": value for i, (_, value) in enumerate(kept)})
        if lane.startswith("fv3"):
            old["_nq"] = np.int64(len(kept))
    old_path = checkpoints[-1].with_name("old.npz")
    np.savez(old_path, **old)
    resumed.load_checkpoint(old_path)
    if lane == "fv3-closed":
        restored = dict(zip(driver.tracer_registry.names, resumed._fv3_duo_restart_bundle["q"], strict=True))
    elif lane.endswith("column"):
        restored = {k: v.data for k, v in resumed.state.tracers.items()}
    else:
        restored = resumed.tracers
    for name in opts:
        np.testing.assert_array_equal(
            restored[name], 0.0 if name in missing_names else final[name])

    if lwf:
        legacy = ModelDriver(cfg._replace(icon_2mom_lprogmelt=False),
                             output_dir=str(tmp_path / "guard"))
    elif lane == "fv3-closed":
        guard_config = cfg._replace(microphysics="kessler", seifert_beheng_variant="gsam_m2005", icon_2mom_lprogmelt=False)
        legacy = ModelDriver(guard_config, output_dir=str(tmp_path / "guard"))
    legacy.setup()
    with pytest.raises(ValueError, match="option tracers") as error:
        legacy.load_checkpoint(checkpoints[-1])
    assert all(name in str(error.value) for name in missing_names)


@pytest.mark.parametrize("scheme,variant,lwf", [
    ("seifert_beheng", "icon_2mom", False),
    ("seifert_beheng", "icon_2mom", True),
    ("icon_cloudice2mom", "gsam_m2005", False),
])
def test_per_rank_option_carry_aux(tmp_path, scheme, variant, lwf):
    import jax.numpy as jnp
    from legoesm.driver.distributed_checkpoint import (
        load_checkpoint_distributed, save_checkpoint_distributed,
    )

    cfg = _s7b_driver_config("compiled", scheme, variant)._replace(icon_2mom_lprogmelt=lwf)
    driver = ModelDriver(cfg, output_dir=str(tmp_path / "run"))
    driver.setup()
    options = option_tracers(cfg)
    for i, tracer in enumerate(options, start=1):
        driver.tracers[tracer.name] = jnp.full_like(driver.q_v, i)
    if lwf:
        for name, value in _LWF_SEEDS.items():
            driver.tracers[name] = jnp.full_like(driver.q_v, value)
    expected = {t.name: driver.tracers[t.name] for t in options}
    aux = driver._checkpoint_carry_aux()
    save_checkpoint_distributed(tmp_path / "rank", driver.state, 0, 1, 0, 0.0,
                                diag_accumulators=aux)
    _, _, _, _, loaded = load_checkpoint_distributed(tmp_path / "rank", 0, 1)
    for name in expected:
        driver.tracers[name] = jnp.zeros_like(driver.q_v)
    driver._carry_aux = dict(loaded)
    driver._restore_dm_tracers_from_carry_aux()
    for name, value in expected.items():
        np.testing.assert_array_equal(driver.tracers[name], value)

    missing = {"qgl", "qhl"} if lwf else set(expected)
    old = {k: v for k, v in aux.items() if k.removeprefix("dmtr_") not in missing}
    save_checkpoint_distributed(tmp_path / "old_rank", driver.state, 0, 1, 0, 0.0,
                                diag_accumulators=old)
    _, _, _, _, driver._carry_aux = load_checkpoint_distributed(tmp_path / "old_rank", 0, 1)
    driver._restore_dm_tracers_from_carry_aux()
    for name, value in expected.items():
        np.testing.assert_array_equal(driver.tracers[name], 0.0 if name in missing else value)
    if lwf:
        legacy = ModelDriver(cfg._replace(icon_2mom_lprogmelt=False),
                             output_dir=tmp_path / "lwf_off")
        legacy.setup()
        legacy._carry_aux = dict(loaded)
        with pytest.raises(ValueError, match="option tracers.*qgl.*qhl"):
            legacy._restore_dm_tracers_from_carry_aux()


@pytest.mark.parametrize("lane", ("per-step", "fv3-column"))
def test_component_factory_uses_resolved_lwf_bound_width(lane, tmp_path):
    cfg = _s7b_driver_config(lane, "seifert_beheng", "icon_2mom")._replace(
        icon_2mom_lprogmelt=True, icon_2mom_lwf_bound_width_rel=0.0)
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()

    dycore = driver.model if lane == "fv3-column" else driver.model.config
    assert driver.physics.micro_config.icon_2mom_lwf_bound_width_rel == 0.0
    assert dycore.icon_2mom_lwf_bound_width_rel == 0.0
