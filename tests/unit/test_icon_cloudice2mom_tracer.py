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


@pytest.mark.parametrize("variant", ["gsam_m2005", "icon_2mom"])
def test_mpas_pe_seifert_beheng_dispatch_and_restart(variant, tmp_path):
    import jax.numpy as jnp

    cfg = config("seifert_beheng")._replace(seifert_beheng_variant=variant)
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    extra = option_tracers(cfg)
    assert tuple(driver.state.tracers) == (
        make_full_moisture_registry().names + tuple(t.name for t in extra))
    if extra:
        micro = MicrophysicsConfig(scheme="seifert_beheng",
                                   seifert_beheng=SeifertBehengConfig(variant=variant))
        dt = 1.0
        seeded, water, widths = _seed_hydrostatic_closure_column(driver.state, micro)
        bridge = make_microphysics_physics(micro, "mpas", dt)
        out = bridge(seeded, driver.grid, driver.sigma)
        _assert_hydrostatic_column_water(seeded, water, widths, out, driver.sigma, dt)
    assert driver.run(segment_callback=lambda *_: None) == "COMPLETED"
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(driver.state))
    if not extra:
        return

    for i, tracer in enumerate(extra, start=1):
        field = driver.state.tracers[tracer.name]
        assert np.all(np.asarray(field.data) >= 0)
        assert field.units == tracer.units
        driver.state.tracers[tracer.name] = field.replace(data=jnp.full_like(field.data, i))
    expected = driver.state
    driver.save_checkpoint(2, 0.0)
    path = tmp_path / "checkpoint_day_0000.npz"
    driver.load_checkpoint(path)
    for actual, saved in zip(jax.tree.leaves(driver.state), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(actual, saved)

    extra_names = {t.name for t in extra}
    with np.load(path) as d:
        old = {k: d[k] for k in d.files if k.removeprefix("trc_") not in extra_names}
    old["tracer_names"] = [name for name in old["tracer_names"] if name not in extra_names]
    old_path = tmp_path / "old.npz"
    np.savez(old_path, **old)
    driver.load_checkpoint(old_path)
    for name, field in driver.state.tracers.items():
        value = 0.0 if name in extra_names else expected.tracers[name].data
        np.testing.assert_array_equal(field.data, value)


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


@pytest.mark.parametrize("scheme,variant", [
    ("seifert_beheng", "gsam_m2005"),
    ("seifert_beheng", "icon_2mom"),
    ("icon_cloudice2mom", "gsam_m2005"),
])
def test_scm_public_option_dispatch_and_subsidence(scheme, variant):
    import jax.numpy as jnp
    from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel
    from legoesm.atmosphere.forcing.scm.scm_forcing import SCMForcing
    from legoesm.atmosphere.physics.combined import PhysicsConfig

    cfg = MicrophysicsConfig(scheme=scheme,
                             seifert_beheng=SeifertBehengConfig(variant=variant))
    extra = option_tracers(cfg)
    subsidence = jnp.full(3, -0.01)
    model = SingleColumnModel.create(
        physics_config=PhysicsConfig(microphysics=cfg), nlev=3, dt=30.0,
        T_profile=jnp.full(3, 285.0), forcing=SCMForcing(subsidence_w=lambda _: subsidence))
    assert tuple(model.state.tracers) == (
        make_full_moisture_registry().names + tuple(t.name for t in extra))
    for t in extra:
        assert model.state.tracers[t.name].units == t.units
    if extra:
        nuclei = model.state.tracers[N_INACT_TRACER]
        model.state.tracers[N_INACT_TRACER] = nuclei.replace(
            data=nuclei.data.at[..., 0].set(100.0))

    final = model.step()
    final = model.step()
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(final))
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
    return state._replace(tracers=fields), water, widths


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


@pytest.mark.parametrize("scheme,variant", [
    ("seifert_beheng", "icon_2mom"),
    ("icon_cloudice2mom", "gsam_m2005"),
])
def test_scm_option_kernel_closes_host_column_water(scheme, variant):
    import jax.numpy as jnp
    from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel, with_prescribed_w
    from legoesm.atmosphere.forcing.scm.scm_forcing import SCMForcing
    from legoesm.atmosphere.physics.combined import PhysicsConfig

    cfg = MicrophysicsConfig(scheme=scheme,
                             seifert_beheng=SeifertBehengConfig(variant=variant))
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
@pytest.mark.parametrize("scheme,variant", [
    ("seifert_beheng", "gsam_m2005"),
    ("icon_cloudice2mom", "gsam_m2005"),
    ("seifert_beheng", "icon_2mom"),
])
def test_spectral_pe_option_run_and_restart(scheme, variant, vertical_coord, column_lane, tmp_path):
    import jax.numpy as jnp

    cfg = config(scheme)._replace(
        grid=GridConfig(grid_type="gaussian", resolution=8, nlev=8, vertical_coord=vertical_coord),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="spectral",
                            dt=300.0, fix_mass=False, energy_fixer=False,
                            column_lane=column_lane),
        seifert_beheng_variant=variant)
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
    run_kwargs = {"segment_callback": lambda *_: None} if column_lane else {}
    assert driver.run(**run_kwargs) == "COMPLETED"
    saved_state = driver.state
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(saved_state))
    for tracer in extra:
        assert np.all(np.asarray(saved_state.tracers[tracer.name].data) >= 0)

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
        extra_names = {t.name for t in extra}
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


@pytest.mark.parametrize("scheme,variant", [
    ("icon_cloudice2mom", "gsam_m2005"),
    ("seifert_beheng", "icon_2mom"),
])
def test_spectral_hybrid_adapter_uses_native_full_level_omega(scheme, variant, monkeypatch, tmp_path):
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
        seifert_beheng_variant=variant)
    driver = ModelDriver(exp, output_dir=tmp_path)
    driver.setup()
    cfg = MicrophysicsConfig(scheme=scheme,
                             seifert_beheng=SeifertBehengConfig(variant=variant))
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
    if variant == "icon_2mom":
        entry_delta = jnp.sum(sum(
            icon._entry_clip(icon.Switches(widths), q[k]) - q[k]
            for k in water[2:]).reshape(mass.shape) * mass, axis=-1)
        assert np.all(np.abs(entry_delta) > 1e-12 * before)
    change = dt * jnp.sum(sum(tendency.tracers[k].data for k in water).reshape(mass.shape)
                          * mass, axis=-1)
    assert np.all(precip > 0)
    assert np.all(np.abs(change + dt * precip.reshape(-1) - entry_delta)
                  <= 1e-12 * (before + entry_delta))
