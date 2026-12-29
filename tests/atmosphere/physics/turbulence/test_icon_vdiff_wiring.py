"""Public MPAS wiring and the explicit surface budget for ICON TTE."""
from collections import namedtuple
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from legoesm import constants
from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
from legoesm.atmosphere.physics.clouds.config import CloudConfig
from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
from legoesm.atmosphere.physics.physics_state import PhysicsState, init_physics_state
from legoesm.atmosphere.physics.radiation.config import RadiationConfig
from legoesm.atmosphere.physics.turbulence import icon_vdiff
from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig, TurbulenceConfig
from legoesm.atmosphere.physics.turbulence.integration import make_turbulence_physics
from legoesm.atmosphere.physics.turbulence.surface_layer import surface_fluxes_at_lowest_level
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
from legoesm.driver.model_driver import ModelDriver
from legoesm.driver.physics_pipeline import turbulence_config_for
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.grids.voronoi import create_voronoi_mesh


def _experiment(scheme="icon_vdiff"):
    return ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=5),
        dycore=DycoreConfig(discretization="mpas", dt=1.0),
        turbulence=scheme, radiation="none", dataset="analytical",
    )


@pytest.fixture(scope="module")
def mpas_column():
    # Same tiny Voronoi/HS setup as test_mpas_step_threads_seeded_carry.
    mesh = create_voronoi_mesh(3)
    sigma = create_sigma_coordinate(5)
    state = held_suarez_init_mpas(mesh, sigma)
    T = state.T.data.astype(jnp.float64)
    state = state._replace(
        T=state.T.replace(data=T),
        u=state.u.replace(data=jnp.full(state.u.data.shape, 4.0, T.dtype)),
        tracers={
            "q_v": state.T.replace(data=jnp.full_like(T, 0.006), name="q_v"),
            "q_c": state.T.replace(data=jnp.full_like(T, 1e-5), name="q_c"),
            "q_i": state.T.replace(data=jnp.full_like(T, 1e-6), name="q_i"),
        },
    )
    return state, mesh, sigma


def _physics(scheme):
    experiment = _experiment(scheme)
    experiment.validate_strict()
    return PhysicsConfig(
        turbulence=turbulence_config_for(experiment),
        radiation=RadiationConfig(
            scheme="none", cloud_config=CloudConfig(scheme="sundqvist")),
    )


def test_public_mpas_step(mpas_column):
    state, mesh, sigma = mpas_column
    cfg = _physics("icon_vdiff")
    ncol, nlev = state.T.data.shape
    seed = init_physics_state(ncol, nlev, cfg, dtype=state.T.data.dtype)
    assert seed.icon_vdiff_state.shape == (ncol, 2, nlev)
    np.testing.assert_array_equal(seed.icon_vdiff_state[:, 0], 1e-4)
    np.testing.assert_array_equal(seed.icon_vdiff_state[:, 1], 0)
    step = make_physics(cfg, model_type="mpas", dt=10.0)
    forcing = {"T_sfc": jnp.full((ncol,), 291.0)}
    out, carry = jax.jit(lambda s, c: step(s, mesh, sigma, c, forcing))(state, seed)
    assert {"q_v", "q_c", "q_i"} <= out.tracer_tendencies.keys()
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(out))
    assert carry.icon_vdiff_state.shape == seed.icon_vdiff_state.shape
    assert carry.icon_vdiff_state.dtype == seed.icon_vdiff_state.dtype
    assert np.isfinite(carry.icon_vdiff_state).all()
    assert np.all(np.any(carry.icon_vdiff_state != seed.icon_vdiff_state, axis=(0, 2)))


@pytest.mark.parametrize("scheme", [ExperimentConfig().turbulence, "louis", "tke"])
def test_inactive_placeholder_is_bitwise_inert(mpas_column, scheme):
    state, mesh, sigma = mpas_column
    cfg = _physics(scheme)
    seed = init_physics_state(*state.T.data.shape, cfg, dtype=state.T.data.dtype)
    legacy_fields = tuple(name for name in PhysicsState._fields if name != "icon_vdiff_state")
    legacy_type = namedtuple("LegacyPhysicsState", legacy_fields)
    step = make_physics(cfg, model_type="mpas", dt=10.0)
    forcing = {"T_sfc": jnp.full(state.p_s.data.shape, 291.0)}
    before, carry_before = step(
        state, mesh, sigma, legacy_type(*(getattr(seed, name) for name in legacy_fields)), forcing)
    after, carry_after = step(state, mesh, sigma, seed, forcing)
    assert jax.tree.structure(before) == jax.tree.structure(after)
    for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    before_leaves = jax.tree.leaves(tuple(getattr(carry_before, name) for name in legacy_fields))
    after_leaves = jax.tree.leaves(tuple(getattr(carry_after, name) for name in legacy_fields))
    for a, b in zip(before_leaves, after_leaves, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert carry_after.icon_vdiff_state is None


@pytest.mark.parametrize("scheme", ["constant", "most", "coare3", "large_yeager", "large_yeager_cesm"])
def test_surface_exchange_export_is_bitwise_additive(scheme):
    arr = lambda x: jnp.array(x, dtype=jnp.float64)
    args = (arr([0.0, 10.0]), arr([0.0, 4.0]), arr([290., 280.]),
            arr([.007, .006]), arr([290., 283.]), arr([.007, .009]), arr([1.2, 1.0]),
            SurfaceLayerConfig(bulk_scheme=scheme), arr([10., 20.]))
    old = surface_fluxes_at_lowest_level(*args)
    new = surface_fluxes_at_lowest_level(*args, return_exchange=True)
    assert len(new) == len(old) + 3
    for a, b in zip(old, new[:len(old)], strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert all(np.isfinite(x).all() for x in new[len(old):])
    # The neutral heat gradient is zero in the first column. Its exchange
    # velocity must still come from the solve, with no flux/gradient quotient.
    assert new[-2][0] > 0


def test_adapter_column_budget_and_planted_sign_error(monkeypatch):
    arr = lambda x: jnp.array([x], dtype=jnp.float64)
    T, u, v = arr([255., 275., 289.]), arr([7., 5., 3.]), arr([-1., 0., 1.])
    qv, qc, qi = arr([.001, .003, .007]), arr([1e-5, 2e-5, 1e-5]), arr([1e-6, 2e-6, 1e-6])
    p, ph = arr([30000., 65000., 95000.]), arr([10000., 50000., 80000., 100000.])
    z, zh = arr([9000., 3000., 300.]), arr([16000., 5500., 1200., 0.])
    skin = arr(291.)
    km, kh = arr([.02]), arr([.03])
    tiles = icon_vdiff.IconVdiffTiles(arr([1.]), skin[:, None], arr([.01]),
                                      arr([.0001]), km, kh)
    dt, sh, lh, evap, tx, ty = 60., arr(30.), arr(50.), arr(2.1e-5), arr(-.1), arr(.03)
    flux = (tx, ty, sh, lh, arr(.3))
    mass = jnp.diff(ph) / constants.g
    cfg = icon_vdiff.IconVdiffLaneConfig(
        surface=SurfaceLayerConfig(prescribed_evap_kg_m2_s=evap))

    def check():
        out, _ = icon_vdiff.icon_vdiff_turbulence(
            u, v, T, qv, icon_vdiff.init_icon_vdiff_state(1, 3, T.dtype),
            p, ph, z, zh, skin, dt, cfg, surface_flux=flux, tiles=tiles,
            q_c=qc, q_i=qi, phis=arr(0.), coriolis=arr(1e-4), lat=arr(.5))
        kinetic = ((u + dt * out.du_dt)**2 + (v + dt * out.dv_dt)**2 - u**2 - v**2) / (2 * dt)
        budgets = (
            jnp.sum(mass * (out.dq_v_dt + out.dq_c_dt + out.dq_i_dt), axis=-1),
            jnp.sum(mass * (constants.c_pd * out.dT_dt + kinetic
                            + constants.L_v * out.dq_v_dt), axis=-1),
            jnp.sum(mass * out.du_dt, axis=-1),
            jnp.sum(mass * out.dv_dt, axis=-1),
        )
        for budget, expected in zip(budgets, (evap, sh + lh, tx, ty), strict=True):
            np.testing.assert_allclose(budget, expected, rtol=0, atol=1e-7)

    check()
    original = icon_vdiff.vdiff_update_boundary

    def wrong_sign(dt, mass, heat, water, *args, **kwargs):
        return original(dt, mass, heat, -water, *args, **kwargs)

    monkeypatch.setattr(icon_vdiff, "vdiff_update_boundary", wrong_sign)
    with pytest.raises(AssertionError):
        check()


def test_checkpoint_missing_placeholder_and_malformed_fail(tmp_path):
    old = ModelDriver(_experiment("none"), output_dir=tmp_path / "old")
    old.setup()
    old._mpas_phys_state = init_physics_state(*old.state.T.data.shape, _physics("none"))
    old.save_checkpoint(0, 0.)
    ckpt, = (tmp_path / "old").glob("checkpoint_day_*.npz")
    new = ModelDriver(_experiment(), output_dir=tmp_path / "new")
    new.setup()
    key = "physstate_icon_vdiff_state"
    with np.load(ckpt) as data:
        assert "physstate_tke" in data.files
        assert key not in data.files
        payload = dict(data)
    with pytest.raises(ValueError, match="icon_vdiff_state"):
        new.load_checkpoint(ckpt)
    for shape in ((new.state.T.data.shape[0], 1, 1), (2, 2, 2)):
        np.savez(ckpt, **payload, **{key: np.zeros(shape)})
        with pytest.raises(ValueError, match="icon_vdiff_state"):
            new.load_checkpoint(ckpt)


def test_cd_grid_nonhydrostatic_factory_refuses():
    with pytest.raises(ValueError, match="CD-grid drops PhysicsState"):
        make_turbulence_physics(TurbulenceConfig(scheme="icon_vdiff"), "nonhydrostatic")


def test_coupled_flux_only_handback_refuses():
    from scripts.run.run_coupled import main

    with pytest.raises(ValueError, match="coupled"):
        main(["--turbulence", "icon_vdiff", "--minimal-physics"], build_only=True)


def test_amip_deck_changes_only_turbulence_selection():
    deck_dir = Path(__file__).resolve().parents[4] / "config/amip"
    source = yaml.safe_load((deck_dir / "amip_sundqvist_l36.yaml").read_text())
    deck = yaml.safe_load((deck_dir / "amip_icon_vdiff.yaml").read_text())
    assert source.pop("turbulence") == "clubb"
    assert deck.pop("turbulence") == "icon_vdiff"
    assert source.pop("clubb_prognostic") is True
    assert source.pop("clubb_trop_cloud_top_press") is not None
    assert source.pop("clubb_lscale_exit_rel_width") == 0.0
    assert deck == source

    source_text = (deck_dir / "amip_sundqvist_l36.yaml").read_text()
    deck_text = (deck_dir / "amip_icon_vdiff.yaml").read_text()
    selection_start = source_text.index("turbulence: clubb")
    selection_end = source_text.index("# NOT SET", selection_start)
    expected_text = (source_text[:selection_start] + "turbulence: icon_vdiff\n"
                     + source_text[selection_end:])
    assert deck_text == expected_text.replace("clubb_trop_cloud_top_press: 15000.0\n", "")


def test_driver_step_and_active_checkpoint_roundtrip(tmp_path):
    config = _experiment()._replace(microphysics="kessler", days=1.0 / 86400.0)
    driver = ModelDriver(config, output_dir=tmp_path / "active")
    driver.setup()
    assert driver.run() == "COMPLETED"
    ncol, nlev = driver.state.T.data.shape
    carry = driver._mpas_phys_state.icon_vdiff_state
    assert carry.shape == (ncol, 2, nlev)
    assert np.isfinite(carry).all()
    assert np.all(np.any(carry != icon_vdiff.init_icon_vdiff_state(ncol, nlev, carry.dtype),
                         axis=(0, 2)))
    driver.save_checkpoint(1, 1.0 / 86400.0)
    ckpt, = (tmp_path / "active").glob("checkpoint_day_*.npz")
    resumed = ModelDriver(config, output_dir=tmp_path / "resume")
    resumed.setup()
    step, day = resumed.load_checkpoint(ckpt)
    np.testing.assert_array_equal(resumed._carry_aux["physstate_icon_vdiff_state"], carry)
    assert resumed.run(start_step=step, start_day=day) == "COMPLETED"


def test_native_land_ice_and_water_conductances_reach_column(mpas_column, monkeypatch):
    state, mesh, sigma = mpas_column
    cfg = _physics("icon_vdiff")
    ncol, nlev = state.T.data.shape
    cell = lambda x: jnp.full((ncol,), x, state.T.data.dtype)
    land, ice, glacier = cell(0.25), cell(0.4), cell(0.2)
    land_km, land_kh = cell(0.04), cell(0.06)
    step = make_turbulence_physics(cfg.turbulence, "mpas", dt=10., f_land=land)
    forcing = {
        "T_sfc": cell(284), "T_sfc_ocean": cell(282), "T_sfc_land": cell(288),
        "T_sfc_water": cell(285), "T_sfc_ice": cell(273), "sea_ice_frac": ice,
        "shflx_land": cell(25), "lhflx_land": cell(50), "evap_land": cell(2e-5),
        "shflx_land_bulk_weight": glacier, "shflx_land_bulk_z0": cell(0.02),
        "T_sfc_glacier": cell(267),
        "icon_vdiff_land_exchange": jnp.stack((land_km, land_kh), axis=-1),
    }
    observed = {}
    down = icon_vdiff.vdiff_down
    bulk = surface_fluxes_at_lowest_level
    import legoesm.atmosphere.physics.turbulence.integration as bridge

    def record_column(column, surface, *args, **kwargs):
        observed.update(column=column, surface=surface)
        return down(column, surface, *args, **kwargs)

    def record_bulk(u, v, T, q, T_sfc, q_sfc, rho, bulk_config, z, **kwargs):
        out = bulk(u, v, T, q, T_sfc, q_sfc, rho, bulk_config, z, **kwargs)
        observed.setdefault(bulk_config.bulk_scheme, []).append(
            (rho * out[-3], rho * out[-2], out[2]))
        return out

    monkeypatch.setattr(icon_vdiff, "vdiff_down", record_column)
    monkeypatch.setattr(bridge, "surface_fluxes_at_lowest_level", record_bulk)
    tendency, _ = step(state, mesh, sigma, init_physics_state(ncol, nlev, cfg), forcing)
    surface = observed["surface"]
    ice_exchange, water_exchange = observed["constant"]
    glacier_kh = observed["most"][0][1]
    weights = jnp.stack(((1 - land) * ice, (1 - land) * (1 - ice),
                         land * (1 - glacier), land * glacier), axis=-1)
    expected_kh = jnp.stack((ice_exchange[1], water_exchange[1], land_kh, glacier_kh), axis=-1)
    expected_km = jnp.stack((ice_exchange[0], water_exchange[0], land_km, land_km), axis=-1)
    np.testing.assert_allclose(surface.kh_tile * surface.factor[:, None], expected_kh, rtol=1e-14)
    np.testing.assert_allclose(surface.km * surface.factor,
                               jnp.sum(weights * expected_km, axis=-1), rtol=1e-14)
    np.testing.assert_allclose(surface.kth * surface.factor,
                               jnp.sum(weights * expected_kh, axis=-1), rtol=1e-14)
    np.testing.assert_array_equal(surface.km, surface.kte)
    column = observed["column"]
    expected_sh = ((1 - land) * (ice * ice_exchange[2] + (1 - ice) * water_exchange[2])
                   + land * ((1 - glacier) * forcing["shflx_land"]
                             + glacier * observed["most"][0][2]))
    np.testing.assert_allclose(tendency.shflx_sfc.data, expected_sh, rtol=1e-14)
    np.testing.assert_allclose(
        jnp.sum(column.mass * tendency.tracer_tendencies["q_v"].data, axis=-1),
        tendency.evap_sfc.data, rtol=1e-12, atol=1e-14)
