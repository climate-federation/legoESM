"""External tracer budgets survive every lat-lon outer conservation fixer."""
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.latlon import create_latlon_grid
from legoesm.ocean.dynamics import ocean_model_latlon_cgrid as implementation
from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import latlon_cgrid_explicit_tracer_sources
from legoesm.ocean.freshwater import FreshwaterForcing
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
from legoesm.ocean.physics.combined import OceanPhysicsConfig
from legoesm.ocean.physics.convection.config import OceanConvectionConfig
from legoesm.ocean.physics.lateral_mixing.config import LateralMixingConfig
from legoesm.ocean.physics.shortwave_penetration import ShortwavePenetrationConfig
from legoesm.ocean.physics.surface_forcing.config import (
    BulkFormulaConfig, FluxFeedbackConfig, PrescribedForcingConfig,
    RestoringConfig, SurfaceForcingConfig,
)
from legoesm.ocean.physics.vertical_mixing.config import VerticalMixingConfig
from legoesm.ocean.sponge import SpongeForcing
from legoesm.ocean.state import LatLonCGridOceanConfig, OceanSurfaceForcing
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

jax.config.update("jax_enable_x64", True)
DT = 600.0
INTEGRATORS = ("forward_euler", "ab2", "leapfrog", "nemo_mlf")


@pytest.fixture(autouse=True)
def fp64():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(previous)


@pytest.fixture
def basin():
    grid = create_latlon_grid(4, 8)
    zc = create_ocean_z_star(n_levels=3, H_max=120.0)
    wet = jnp.ones((4, 8)).at[0].set(0.0).at[-1].set(0.0)
    state = rest_state_latlon_cgrid_ocean(
        grid, zc, land_mask_override=wet,
        H_bathy_override=jnp.full_like(wet, 120.0))
    pattern = jnp.arange(8)[None, :, None] / 8.0
    state = state._replace(
        T=state.T.replace(data=jnp.broadcast_to(8.0 + pattern, state.T.data.shape)),
        S=state.S.replace(data=jnp.broadcast_to(34.0 + pattern, state.S.data.shape)))
    physics = OceanPhysicsConfig(
        vertical_mixing=VerticalMixingConfig(scheme="none"),
        lateral_mixing=LateralMixingConfig(scheme="none"),
        convection=OceanConvectionConfig(scheme="none"),
        surface_forcing=SurfaceForcingConfig(scheme="none"),
        shortwave_penetration=None)
    cfg = LatLonCGridOceanConfig.from_flat(
        A_h=0.0, K_h=0.0, A_v=0.0, K_v=0.0, bottom_drag_r=0.0,
        implicit_vertical_mixing=True, use_conservation_fixer=True,
        fix_heat=True, fix_salt=True, fix_volume=False,
        frictional_heating=False,      # the forcing's heat alone is budgeted here
        enable_runtime_checks=False, physics=physics)
    return grid, zc, cfg, state


def model(basin, oi="forward_euler", **changes):
    grid, zc, cfg, _ = basin
    if oi in ("leapfrog", "nemo_mlf"):
        changes.update(coriolis_scheme="explicit_ab2", vorticity_scheme="een_total")
    if oi == "nemo_mlf":
        changes["zdf_implicit_solver_evaluation"] = "nemo_literal"
    return implementation.LatLonCGridOceanModel(
        grid, zc, cfg.replace_flat(outer_integrator=oi, **changes))


def advance(m, state, **forcing):
    fn = {"forward_euler": m._step_impl, "ab2": m._ab2_step,
          "leapfrog": m._leapfrog_step, "nemo_mlf": m._nemo_mlf_step}
    return fn[m.config.outer_integrator](state, DT, **forcing)


def thickness(m, state):
    return np.asarray(compute_layer_thickness(
        state.eta.data, state.H_bathy.data, m.z_coord,
        min_water_column_m=m.config.min_water_column_m))


def content(m, state):
    h = thickness(m, state)
    return np.stack([np.sum(np.asarray(getattr(state, name).data) * h, axis=-1)
                     for name in ("T", "S")])


def total(m, state, columns):
    return np.sum(columns * np.asarray(m.grid.area * state.land_mask.data), axis=(-2, -1))


def roundoff(m, state):
    return 64 * np.finfo(np.float64).eps * np.maximum(
        total(m, state, np.abs(content(m, state))), 1.0)


def assert_budget(m, state, result, expected):
    error = total(m, state, content(m, result) - content(m, state)) - expected
    assert np.all(np.abs(error) <= roundoff(m, state)), (error, expected)


def assert_uniform_correction(state, on, off):
    wet = np.broadcast_to(np.asarray(state.land_mask.data)[..., None] > 0,
                          state.T.data.shape)
    for name in ("T", "S"):
        delta = np.asarray(getattr(on, name).data - getattr(off, name).data)[wet]
        np.testing.assert_allclose(delta, delta[0], rtol=0, atol=2e-12)


@contextmanager
def applied_freshwater(monkeypatch):
    """Observe the closure's actual receiving tracers/thickness, without re-evaluating it."""
    columns = {"heat": [], "salt": []}

    def wrap(name, patch):
        original = getattr(implementation, name)

        def observe(*args, **kwargs):
            value = original(*args, **kwargs)
            if name == "virtual_closure_temperature_twin":
                columns["heat"].append(np.asarray(value * args[2]))
            elif name == "virtual_salt_flux":
                columns["salt"].append(np.asarray(value * kwargs["dz_0"]))
            elif name == "normalized_virtual_salt_flux":
                columns["salt"].append(np.asarray(value * args[2]))
            elif name == "runoff_spread_virtual_salt_tendency_3d":
                columns["salt"].append(np.asarray(jnp.sum(value * args[2], axis=-1)))
            else:
                dS, dT = value
                columns["heat"].append(np.asarray(jnp.sum(dT * args[3], axis=-1)))
                columns["salt"].append(np.asarray(jnp.sum(dS * args[3], axis=-1)))
            return value

        patch.setattr(implementation, name, observe)

    with monkeypatch.context() as patch:
        for name in ("virtual_closure_temperature_twin", "virtual_salt_flux",
                     "normalized_virtual_salt_flux", "runoff_spread_virtual_salt_tendency_3d",
                     "real_freshwater_dilution_tendencies"):
            wrap(name, patch)
        yield columns


def forcing_case(basin, case, implicit=False):
    _, _, cfg, state = basin
    z = jnp.zeros_like(state.eta.data)
    q = 90.0 + 30.0 * jnp.arange(8)[None, :] / 8.0 + z
    sf = OceanSurfaceForcing(sw_down=None, q_net=q, tau_x=z, tau_y=z, freshwater=None)
    changes = {"surface_forcing_implicit": implicit}
    kwargs = {"surface_forcing": sf}
    physics = cfg.physics
    if case == "salt_flux":
        kwargs["surface_forcing"] = sf._replace(q_net=None, salt_flux=1e-4 + z)
    elif case.startswith("shortwave_"):
        if case == "shortwave_pipeline":
            physics = physics._replace(shortwave_penetration=ShortwavePenetrationConfig())
            kwargs["surface_forcing"] = sf._replace(q_net=None, sw_down=q)
        else:
            kwargs["surface_forcing"] = sf._replace(sw_down=0.7 * q)
            scheme = case.removeprefix("shortwave_")
            sf_cfg = SurfaceForcingConfig(scheme="none", shortwave_scheme=scheme)
            physics = physics._replace(surface_forcing=sf_cfg)
            if scheme in ("sweeney_2band", "ohlmann_2003"):
                kwargs["surface_forcing"] = kwargs["surface_forcing"]._replace(chl=0.2 + z)
    elif case in ("prescribed", "restoring", "combined", "bulk_formulas", "flux_feedback",
                  "feedback_solar", "feedback_piston"):
        scheme = "flux_feedback" if case.startswith("feedback_") else case
        sf_cfg = SurfaceForcingConfig(
            scheme=scheme,
            prescribed=PrescribedForcingConfig(Q_net=100.0, E_minus_P=1e-5),
            restoring=RestoringConfig(T_profile="constant", T_star_eq=15.0, S_star=36.0),
            bulk_formulas=BulkFormulaConfig(U_a=0.0, SW_down=300.0),
            flux_feedback=FluxFeedbackConfig(
                penetrative_shortwave=case == "feedback_solar",
                salt_restore_piston=case == "feedback_piston"))
        physics = physics._replace(surface_forcing=sf_cfg)
        kwargs = {}
        if scheme == "flux_feedback":
            kwargs["surface_forcing"] = sf._replace(
                q_net=None, q_prescribed=q, q_feedback=10.0 + z,
                T_feedback_target=15.0 + z, S_restore_target=36.0 + z,
                q_solar=q if case == "feedback_solar" else None,
                S_restore_piston=1e-5 + z if case == "feedback_piston" else None)
    elif case.startswith("sponge"):
        kwargs = {"sponge": SpongeForcing(gamma=1e-5 + z,
                                          T_ref=state.T.data + 2.0,
                                          S_ref=state.S.data + 1.0)}
        changes["sponge_forcing_implicit"] = case == "sponge_implicit"
    elif case.startswith(("virtual", "real", "fw_restoring")):
        kwargs = {"freshwater": FreshwaterForcing(
            precip=0.02 + z, evap=0.003 + z, runoff=0.01 + z, ice_fw=0.002 + z,
            restoring=0.004 + z)}
        changes["normalize_freshwater"] = "normalized" in case
        changes["freshwater_salinity"] = "local" if "local" in case else "s_ref"
        if "spread" in case:
            changes["runoff_depth_spread_m"] = 80.0
        if case.startswith("real"):
            changes["freshwater_closure"] = "real_freshwater"
        if case == "fw_restoring":
            # restoring water has its heat in q_net and no salt: rivers give the signal
            kwargs["freshwater"] = FreshwaterForcing(z, z, 0.02 + z, z, restoring=0.02 + z)
    changes["physics"] = physics
    return changes, kwargs


CASES = (
    "q_net", "salt_flux", "shortwave_auto", "shortwave_jerlov_2band",
    "shortwave_sweeney_2band", "shortwave_ohlmann_2003", "shortwave_pipeline",
    "prescribed", "restoring", "combined", "bulk_formulas", "flux_feedback",
    "feedback_solar", "feedback_piston", "sponge_explicit", "sponge_implicit",
    "virtual", "virtual_local", "virtual_normalized", "virtual_spread",
    "virtual_normalized_spread", "fw_restoring", "real", "real_spread",
    "real_normalized_spread", "real_cold",
)


@pytest.mark.parametrize("oi", INTEGRATORS)
@pytest.mark.parametrize("case", CASES)
def test_source_budget_and_uniform_drift_correction(basin, monkeypatch, oi, case):
    changes, forcing = forcing_case(basin, case)
    state = basin[3]
    if case == "real_cold":
        state = state._replace(T=state.T.replace(data=state.T.data - 8.2))
    m = model(basin, oi, **changes)
    off_model = model(basin, oi, use_conservation_fixer=False, **changes)
    # With all interior tracer mixing disabled, these are the applied explicit
    # source rates. Advection is advanced separately in thickness form.
    tend = m.tendencies(state, forcing.get("surface_forcing"),
                        sponge=forcing.get("sponge"), dt=DT)
    h0 = thickness(m, state)
    explicit = DT * np.stack([np.sum(np.asarray(rate.data) * h0, axis=-1)
                              for rate in (tend.dT_dt, tend.dS_dt)])
    with applied_freshwater(monkeypatch) as fw_columns:
        off = advance(off_model, state, **forcing)
    for index, name in enumerate(("heat", "salt")):
        if fw_columns[name]:
            # The two-pass leapfrog's Nbb evaluation is discarded.
            explicit[index] += DT * fw_columns[name][0]
    weight = 1.5 + m.config.ab2_epsilon if oi == "ab2" else 1.0
    expected = weight * total(m, state, explicit)
    for rate in (tend.surface_tracer_forcing, tend.tracer_source):
        if rate is not None:
            implicit_columns = DT * np.stack([
                np.sum(np.asarray(r.data) * thickness(m, off), axis=-1)
                for r in (rate.dT_dt, rate.dS_dt)])
            expected += total(m, state, implicit_columns)
    # Without the fixer the ocean must really gain what the sources gave.  Forward Euler
    # conserves to round-off.  The others extrapolate concentrations: 1e-6 of the source here,
    # but not small while fresh water changes the layer thickness, which is what they need the
    # fixer for.
    error = np.abs(total(m, state, content(m, off) - content(m, state)) - expected)
    if oi == "forward_euler":
        assert np.all(error <= roundoff(m, state)), (error, expected)
    elif not fw_columns["heat"]:
        assert np.all(error <= 1e-4 * np.max(np.abs(expected))), (error, expected)
    on = advance(m, state, **forcing)
    assert_budget(m, state, on, expected)
    assert_uniform_correction(state, on, off)

    original = implementation.ocean_conservation_fixer

    def zero_gains(*args, **kwargs):
        kwargs.update(expected_dHeat=0.0, expected_dSalt=0.0)
        return original(*args, **kwargs)

    monkeypatch.setattr(implementation, "ocean_conservation_fixer", zero_gains)
    broken = advance(m, state, **forcing)
    assert np.any(np.abs(expected) > 10 * roundoff(m, state)), case
    with pytest.raises(AssertionError):
        assert_budget(m, state, broken, expected)


@pytest.mark.parametrize("oi", INTEGRATORS)
@pytest.mark.parametrize("case", ("q_net", "restoring", "flux_feedback", "feedback_solar"))
def test_implicit_surface_source_budget(basin, monkeypatch, oi, case):
    changes, forcing = forcing_case(basin, case, implicit=True)
    state = basin[3]
    m = model(basin, oi, **changes)
    off_model = model(basin, oi, use_conservation_fixer=False, **changes)
    off = advance(off_model, state, **forcing)
    on = advance(m, state, **forcing)
    # An implicit source is linear and acts after transport, so the fixer-off step with
    # forcing minus the one without is an independent source budget, free of the transport drift.
    unforced = advance(model(basin, oi, use_conservation_fixer=False), state)
    expected = total(m, state, content(m, off) - content(m, unforced))
    assert_budget(m, state, on, expected)
    assert_uniform_correction(state, on, off)
    original = implementation.ocean_conservation_fixer

    def zero_gains(*args, **kwargs):
        kwargs.update(expected_dHeat=0.0, expected_dSalt=0.0)
        return original(*args, **kwargs)

    monkeypatch.setattr(implementation, "ocean_conservation_fixer", zero_gains)
    with pytest.raises(AssertionError):
        assert_budget(m, state, advance(m, state, **forcing), expected)


@pytest.mark.parametrize("oi", ("ab2", "leapfrog", "nemo_mlf"))
def test_changing_heat_and_salt_with_history(basin, oi):
    state = basin[3]
    m = model(basin, oi)
    off_model = model(basin, oi, use_conservation_fixer=False)
    on = state
    previous = np.zeros(2)
    for scale in (1.0, -0.5, 2.0):
        z = jnp.zeros_like(state.eta.data)
        sf = OceanSurfaceForcing(None, scale * (100.0 + z), z, z, None,
                                 salt_flux=scale * (1e-4 + z))
        source = total(m, state, DT * np.stack([
            np.asarray(sf.q_net) / (m.config.rho_0 * constants.c_sw),
            1e3 * np.asarray(sf.salt_flux) / m.config.rho_0]))
        if oi == "ab2":
            expected = (1.5 + m.config.ab2_epsilon) * source - (
                0.5 + m.config.ab2_epsilon) * previous
        elif on.u_before is None:
            expected = source
        else:
            before = on._replace(T=on.T_before, S=on.S_before, eta=on.eta_before)
            expected = total(m, on, content(m, before) - content(m, on)) + 2 * source
        entry = on
        on = advance(m, on, surface_forcing=sf)
        off = advance(off_model, entry, surface_forcing=sf)
        assert_budget(m, entry, on, expected)
        assert_uniform_correction(entry, on, off)
        previous = source


def test_ab2_scan_and_restart_preserve_source_history(basin, tmp_path):
    from legoesm.ocean.restart import load_run_restart, save_run_restart

    m = model(basin, "ab2")
    state = basin[3]
    changes, forcing = forcing_case(basin, "q_net")
    seeded = m.seed_scan_carry(state, DT, **forcing)
    assert seeded.fixer_forcing_prev is not None
    on = advance(m, state, **forcing)
    path = save_run_restart(tmp_path / "r.npz", on, step=1, time_days=DT / 86400.0,
                            grid_type="latlon", dt_seconds=DT)
    loaded, _, _ = load_run_restart(path, on, grid_type="latlon", dt_seconds=DT)
    np.testing.assert_array_equal(loaded.fixer_forcing_prev, on.fixer_forcing_prev)
    for fn in (advance, lambda model, state, **kw: model.seed_scan_carry(state, DT, **kw)):
        with pytest.raises(ValueError, match="fixer_forcing_prev"):
            fn(m, on._replace(fixer_forcing_prev=None), **forcing)


def test_global_column_reduction_uses_collective(basin, monkeypatch):
    m = model(basin)
    state = basin[3]
    columns = jnp.ones((2,) + state.eta.data.shape).at[1].multiply(2.0)
    monkeypatch.setattr(implementation, "ocean_global_sum", lambda x: 3 * x)
    np.testing.assert_allclose(m._fixer_global_gains(columns, state, m.grid),
                               3 * total(m, state, np.asarray(columns)), rtol=2e-15)


def test_source_helper_is_jittable_and_differentiable(basin):
    m = model(basin)
    state = basin[3]
    z = jnp.zeros_like(state.eta.data)

    def gain(q):
        sf = OceanSurfaceForcing(None, q + z, z, z, None)
        dT, _ = latlon_cgrid_explicit_tracer_sources(state, m.grid, m.z_coord, m.config, sf)
        return jnp.sum(dT)

    derivative = jax.jit(jax.grad(gain))(100.0)
    assert jnp.isfinite(derivative) and derivative > 0


@pytest.mark.parametrize("oi", INTEGRATORS)
@pytest.mark.parametrize("fix_volume", (False, True))
def test_partial_cells_keep_deposited_solar_including_bottom_loss(basin, monkeypatch, oi,
                                                                 fix_volume):
    from legoesm.ocean.vertical import create_partial_cell_coordinate

    grid, zc, cfg, state = basin
    wet = state.land_mask.data
    bathy = (12.0 + 2.0 * jnp.arange(8)[None, :]) * wet
    partial = create_partial_cell_coordinate(zc, bathy)
    state = rest_state_latlon_cgrid_ocean(
        grid, zc, land_mask_override=wet, H_bathy_override=bathy)
    state = state._replace(
        T=state.T.replace(data=jnp.full_like(state.T.data, 8.0)),
        S=state.S.replace(data=jnp.full_like(state.S.data, 34.0)))
    partial_basin = grid, partial, cfg, state
    changes, forcing = forcing_case(partial_basin, "feedback_solar", implicit=True)
    changes["fix_volume"] = fix_volume
    m = model(partial_basin, oi, **changes)
    off_model = model(partial_basin, oi, use_conservation_fixer=False, **changes)
    sf = forcing["surface_forcing"]
    tend = m.tendencies(state, sf, dt=DT)
    source = tend.surface_tracer_forcing
    deposited = DT * np.stack([
        np.sum(np.asarray(rate.data) * thickness(m, state), axis=-1)
        for rate in (source.dT_dt, source.dS_dt)])
    expected = total(m, state, deposited)
    # The penetrative feedback scheme masks sub-bottom light; replacing its
    # actual deposition by q_prescribed+q_solar is wrong in a shallow column.
    full_solar = total(m, state, DT * np.stack([
        np.asarray(sf.q_prescribed + sf.q_feedback * (sf.T_feedback_target - 8.0)
                   + sf.q_solar) / (cfg.rho_0 * constants.c_sw),
        np.zeros_like(wet)]))[0]
    assert expected[0] < full_solar
    on, off = advance(m, state, **forcing), advance(off_model, state, **forcing)
    assert_budget(m, state, on, expected)
    assert_uniform_correction(state, on, off)
    original = implementation.ocean_conservation_fixer

    def zero_gains(*args, **kwargs):
        kwargs.update(expected_dHeat=0.0, expected_dSalt=0.0)
        return original(*args, **kwargs)

    monkeypatch.setattr(implementation, "ocean_conservation_fixer", zero_gains)
    with pytest.raises(AssertionError):
        assert_budget(m, state, advance(m, state, **forcing), expected)


@pytest.mark.parametrize("oi", INTEGRATORS)
def test_volume_fixer_preserves_surface_gains_on_moving_geometry(basin, oi):
    state = basin[3]
    changes, forcing = forcing_case(basin, "q_net")
    m = model(basin, oi, fix_volume=True, **changes)
    off = advance(model(basin, oi, use_conservation_fixer=False, **changes), state, **forcing)
    on = advance(m, state, **forcing)
    weight = 1.5 + m.config.ab2_epsilon if oi == "ab2" else 1.0
    expected = total(m, state, DT * weight * np.stack([
        np.asarray(forcing["surface_forcing"].q_net) / (m.config.rho_0 * constants.c_sw),
        np.zeros_like(state.eta.data)]))
    assert_budget(m, state, on, expected)
    # Reconstruct the fixer's receiving geometry without applying tracer fixes.
    projected = implementation.ocean_conservation_fixer(
        off, state, m.grid, m.z_coord, m.config.replace_flat(fix_heat=False, fix_salt=False))
    assert_uniform_correction(state, on, projected)


def test_ab2_scan_carries_changing_forcing(basin):
    m = model(basin, "ab2")
    state = basin[3]
    z = jnp.zeros_like(state.eta.data)
    scales = jnp.asarray([1.0, -0.5])
    sf = OceanSurfaceForcing(None, 100.0 + z, z, z, None)
    seeded = m.seed_scan_carry(state, DT, surface_forcing=sf)

    def step(st, scale):
        return advance(m, st, surface_forcing=sf._replace(q_net=scale * sf.q_net)), None

    scanned, _ = jax.lax.scan(step, seeded, scales)
    reference = seeded
    for scale in scales:
        reference, _ = step(reference, scale)
    for name in ("T", "S", "eta"):
        np.testing.assert_allclose(getattr(scanned, name).data,
                                   getattr(reference, name).data, rtol=0, atol=2e-12)
    assert scanned.fixer_forcing_prev.shape == state.eta.data.shape + (2,)
    np.testing.assert_allclose(scanned.fixer_forcing_prev,
                               reference.fixer_forcing_prev, rtol=0, atol=2e-12)


def test_ab2_freshwater_history_uses_each_steps_applied_content(basin, monkeypatch):
    state = basin[3]
    m = model(basin, "ab2")
    off_model = model(basin, "ab2", use_conservation_fixer=False)
    previous = np.zeros(2)
    for scale in (1.0, -0.5, 2.0):
        z = jnp.zeros_like(state.eta.data)
        fw = FreshwaterForcing(0.02 * scale + z, z, 0.01 * scale + z, z)
        with applied_freshwater(monkeypatch) as columns:
            off = advance(off_model, state, freshwater=fw)
        source = total(m, state, DT * np.stack([columns["heat"][0], columns["salt"][0]]))
        expected = ((1.5 + m.config.ab2_epsilon) * source
                    - (0.5 + m.config.ab2_epsilon) * previous)
        on = advance(m, state, freshwater=fw)
        assert_budget(m, state, on, expected)
        assert_uniform_correction(state, on, off)
        assert np.any(np.asarray(on.eta.data) != np.asarray(state.eta.data))
        state, previous = on, source


@pytest.mark.parametrize("case, message", (("rk3_ws", "stage tracer sources"),
                                           ("freeze_floor", "heat-source budget"),
                                           ("open_boundary", "open-boundary")))
@pytest.mark.parametrize("oi", INTEGRATORS)
def test_unbudgeted_sources_are_refused(basin, oi, case, message):
    m = model(basin, oi)
    cfg = m.config
    kwargs = {}
    if case == "rk3_ws":
        cfg = cfg.replace_flat(tracer_time_integrator="rk3_ws")
    elif case == "freeze_floor":
        cfg = cfg.replace_flat(freeze_floor=True)
    else:
        st = basin[3]
        kwargs["sponge"] = SpongeForcing(jnp.zeros_like(st.eta.data), st.T.data,
                                         st.S.data, open_boundary=object())
    with pytest.raises(ValueError, match=message):
        m._step_impl(basin[3], DT, config=cfg, **kwargs)


@pytest.mark.parametrize("scheme", ("tke", "catke"))
def test_surface_budget_does_not_construct_interior_mixing(basin, scheme):
    grid, zc, cfg, state = basin
    cfg = cfg.replace_flat(physics=cfg.physics._replace(
        vertical_mixing=VerticalMixingConfig(scheme=scheme)))
    z = jnp.zeros_like(state.eta.data)
    sf = OceanSurfaceForcing(None, 100.0 + z, z, z, None)
    dT, _ = latlon_cgrid_explicit_tracer_sources(state, grid, zc, cfg, sf)
    expected = total(model(basin), state, np.stack([
        DT * np.sum(np.asarray(dT) * thickness(model(basin), state), axis=-1),
        np.zeros_like(z)]))[0]
    np.testing.assert_allclose(expected, total(model(basin), state, np.stack([
        DT * np.asarray(sf.q_net) / (cfg.rho_0 * constants.c_sw),
        np.zeros_like(z)]))[0], rtol=2e-15)


@pytest.mark.parametrize("oi", ("forward_euler", "ab2"))
def test_full_step_heat_gradient_includes_the_source(basin, oi):
    m = model(basin, oi, surface_forcing_implicit=True)
    state = basin[3]
    z = jnp.zeros_like(state.eta.data)
    wa = m.grid.area * state.land_mask.data

    def objective(q):
        sf = OceanSurfaceForcing(None, q + z, z, z, None)
        result = m.step(state, DT, surface_forcing=sf)
        h = compute_layer_thickness(result.eta.data, result.H_bathy.data, m.z_coord,
                                    min_water_column_m=m.config.min_water_column_m)
        return jnp.sum(result.T.data * h * wa[..., None])

    derivative = jax.jit(jax.grad(objective))(100.0)
    expected = DT * jnp.sum(wa) / (m.config.rho_0 * constants.c_sw)
    np.testing.assert_allclose(derivative, expected, rtol=2e-12)


@pytest.mark.parametrize("oi", INTEGRATORS)
def test_unforced_euler_start_is_bit_identical(basin, monkeypatch, oi):
    m = model(basin, oi)
    state = basin[3]
    fixed = advance(m, state)
    original = implementation.ocean_conservation_fixer

    def legacy_target(*args, **kwargs):
        kwargs.update(expected_dHeat=0.0, expected_dSalt=0.0)
        return original(*args, **kwargs)

    monkeypatch.setattr(implementation, "ocean_conservation_fixer", legacy_target)
    legacy = advance(m, state)
    for name in ("T", "S", "eta", "u", "v"):
        np.testing.assert_array_equal(getattr(fixed, name).data, getattr(legacy, name).data)
