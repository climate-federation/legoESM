"""ICON COSMO host state, cold start and column coupling."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
from legoesm.atmosphere.physics.physics_state import init_physics_state, update_physics_state
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.atmosphere.physics.turbulence.icon_turb import (
    IconTurbColumn,
    IconTurbInitialization,
    IconTurbSurface,
    icon_half_level_kinematics,
    icon_turb_surface,
    icon_turb_turbulence,
    initialize_icon_turb,
    pack_icon_turb_carry,
    unpack_icon_turb_carry,
)
from legoesm.atmosphere.physics.turbulence.icon_turb_utilities import IconTurbConfig
from legoesm.atmosphere.physics.turbulence.icon_turb_vertdiff import host_vertdiff
from legoesm.atmosphere.physics.turbulence.integration import (
    _read_turb_carry,
    turbulence_carry_field,
    turbulence_scheme_traits,
)


@pytest.fixture
def initial_column():
    z_half = jnp.array([[6000., 4700., 3500., 2400., 1500., 700., 200., 50., 0.]])
    z_full = 0.5 * (z_half[:, 1:] + z_half[:, :-1])
    p_half = constants.p_ref * jnp.exp(-z_half / 8500)
    p_full = constants.p_ref * jnp.exp(-z_full / 8500)
    temperature = 300. - 0.006 * z_full
    column = IconTurbColumn(
        u=5. + 0.001 * z_full, v=1. - 0.0001 * z_full,
        temperature=temperature, q_v=0.014 * jnp.exp(-z_full / 2000),
        q_c=jnp.zeros_like(z_full), p_full=p_full, p_half=p_half,
        z_full=z_full, z_half=z_half, rho=p_full / (constants.R_d * temperature),
        layer_mass=jnp.diff(p_half, axis=-1) / constants.g,
    )
    one = jnp.ones_like(p_half[:, 0])
    surface = IconTurbSurface(
        T_sfc=301. * one, q_sfc=0.018 * one, z0=0.001 * one,
        land_frac=0. * one, sea_ice_frac=0. * one, sai=1.5 * one,
        l_pat=0. * one, trop_mask=one, innertrop_mask=one,
    )
    return IconTurbInitialization(column, surface, 3000. * one, 5, 60.)


def test_cold_start_and_carry(initial_column):
    cfg = PhysicsConfig(turbulence=TurbulenceConfig(scheme="icon_turb"))
    phys = init_physics_state(1, 8, cfg, icon_turb_initial=initial_column)
    packed = phys.icon_turb_state
    assert packed.shape == (1, 8, 9)
    assert bool(jnp.all(jnp.isfinite(packed)))
    carry = unpack_icon_turb_carry(packed)
    assert bool(jnp.all(carry.tke > 0))
    assert bool(jnp.all(carry.tkvm[:, 1:] > 0))
    assert bool(jnp.all(carry.tkvh[:, 1:] > 0))
    assert float(carry.tvm[0]) > 0
    np.testing.assert_array_equal(packed[:, 4, 8:], 0)
    np.testing.assert_array_equal(packed[:, 5:], 0)

    # Distinct nonzero values make a swapped row or coefficient slot visible.
    packed = pack_icon_turb_carry(carry._replace(ut_sso=initial_column.column.u,
                                                 vt_sso=initial_column.column.v))
    np.testing.assert_array_equal(packed[:, 5, :-1], initial_column.column.u)
    np.testing.assert_array_equal(packed[:, 6, :-1], initial_column.column.v)
    np.testing.assert_array_equal(packed[:, 5:7, -1], 0)
    np.testing.assert_array_equal(pack_icon_turb_carry(unpack_icon_turb_carry(packed)), packed)
    updated = update_physics_state(phys, {"icon_turb_state": packed})
    field = turbulence_carry_field("icon_turb", None)
    assert turbulence_scheme_traits("icon_turb").carries_energy
    np.testing.assert_array_equal(_read_turb_carry(updated, field, 1, 8, None, None), packed)


@pytest.mark.parametrize("case", ["other_grid", "other_scheme", "missing_area", "zero_area"])
def test_direct_icon_turb_grid_spacing_validation(case):
    from legoesm.core.grid_adapters import SingleColumnGrid
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import build_physics_pipeline
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate

    grid = create_latlon_grid(4, 8)
    sigma = create_sigma_coordinate(8)
    cfg = ExperimentConfig(turbulence="icon_turb", convection="none", radiation="none",
                           microphysics="none", gravity_wave_drag="none")
    if case == "other_grid":
        with pytest.raises(ValueError, match="column_area is only used"):
            build_physics_pipeline(grid, sigma, cfg, column_area=1.)
    elif case == "other_scheme":
        column = SingleColumnGrid(jnp.zeros(1), jnp.zeros(1))
        with pytest.raises(ValueError, match="column_area is only used"):
            build_physics_pipeline(column, sigma, cfg._replace(turbulence="none"), column_area=1.)
    elif case == "missing_area":
        with pytest.raises(ValueError, match="requires host grid cell area"):
            build_physics_pipeline(grid, sigma, cfg, spacing_grid=SimpleNamespace())
    else:
        with pytest.raises(ValueError, match="requires positive finite host grid spacing"):
            build_physics_pipeline(grid, sigma, cfg, spacing_grid=SimpleNamespace(grid_area=jnp.zeros(1)))


def test_direct_icon_turb_single_column_uses_explicit_area(initial_column, monkeypatch):
    from legoesm.atmosphere.physics.turbulence import icon_turb
    from legoesm.atmosphere.physics.turbulence.integration import icon_hydrostatic_initial_inputs
    from legoesm.core.field import Field
    from legoesm.core.grid_adapters import SingleColumnGrid
    from legoesm.core.state import HydrostaticState
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import build_physics_pipeline
    from legoesm.grids.vertical import create_sigma_coordinate

    col, surface, spacing, _, dt = initial_column
    nlev = col.temperature.shape[-1]
    grid = SingleColumnGrid(jnp.zeros(1), jnp.zeros(1))
    sigma = create_sigma_coordinate(nlev)
    cfg = ExperimentConfig(turbulence="icon_turb", convection="none", radiation="none",
                           microphysics="none", gravity_wave_drag="none")
    for invalid in (None, True, np.bool_(True)):
        with pytest.raises(ValueError, match="SingleColumnGrid.*column_area"):
            build_physics_pipeline(grid, sigma, cfg, column_area=invalid)

    pipeline = build_physics_pipeline(grid, sigma, cfg, column_area=float(spacing[0] ** 2))
    pipeline.run_has_no_land = True
    p_s = col.p_half[:, -1]
    z_sfc = jnp.zeros_like(p_s)
    z_col = jnp.zeros_like(col.temperature)
    state = HydrostaticState(u=Field(col.u), v=Field(col.v), T=Field(col.temperature),
                             p_s=Field(p_s), phis=Field(z_sfc),
                             tracers={"q_v": Field(col.q_v), "q_c": Field(col.q_c)})
    config = TurbulenceConfig(scheme="icon_turb", icon_turb=pipeline.turbulence_config)
    initial = icon_hydrostatic_initial_inputs(
        config, state, grid, sigma, dt, T_sfc=surface.T_sfc, land_frac=z_sfc,
        forcing={"sea_ice_frac": surface.sea_ice_frac})
    packed = init_physics_state(
        1, nlev, PhysicsConfig(turbulence=config), icon_turb_initial=initial).icon_turb_state
    column_step = icon_turb.icon_turb_column_step
    seen = []

    def capture_inputs(*args, **kwargs):
        seen.append((kwargs["l_hori"], kwargs["hdef2"], kwargs["hdiv"]))
        return column_step(*args, **kwargs)

    monkeypatch.setattr(icon_turb, "icon_turb_column_step", capture_inputs)
    out = pipeline.physics_step_no_rad(
        col.temperature, p_s, col.q_v, col.q_c, z_col, z_sfc, col.u, col.v,
        surface.T_sfc, surface.sea_ice_frac, grid.grid_lat, dt,
        z_col, z_sfc, z_sfc, z_sfc, z_sfc, z_sfc, icon_turb_state=packed)
    l_hori, hdef2, hdiv = seen[0]
    np.testing.assert_array_equal(l_hori, spacing)
    np.testing.assert_array_equal(hdef2, z_col)
    np.testing.assert_array_equal(hdiv, z_col)
    assert np.isfinite(out.icon_turb_state).all()
    assert bool(jnp.any(out.icon_turb_state != packed))


@pytest.mark.parametrize("stored", [None, jnp.zeros((1, 1, 1))])
def test_runtime_refuses_missing_or_placeholder_carry(stored):
    phys = init_physics_state(1, 8, PhysicsConfig())._replace(icon_turb_state=stored)
    with pytest.raises(ValueError, match=r"requires PhysicsState.icon_turb_state"):
        _read_turb_carry(phys, "icon_turb_state", 1, 8, None, None)


def test_icon_checkpoint_requires_its_selected_leaves(initial_column):
    default = PhysicsConfig()
    with pytest.raises(ValueError, match="requires turbulence='icon_turb'"):
        init_physics_state(1, 8, default._replace(
            radiation=default.radiation._replace(cloud_scheme="icon_koe")))
    cfg = default._replace(turbulence=TurbulenceConfig(scheme="icon_turb"))
    with pytest.raises(ValueError, match="initial atmospheric"):
        init_physics_state(1, 8, cfg)
    with pytest.raises(ValueError, match=r"nlev \+ 1 >= 8"):
        init_physics_state(1, 6, cfg, icon_turb_initial=initial_column)
    with pytest.raises(ValueError, match=r"requires PhysicsState.icon_turb_state"):
        init_physics_state(1, 8, cfg, icon_checkpoint={})

    koe = cfg._replace(radiation=cfg.radiation._replace(cloud_scheme="icon_koe"))
    phys = init_physics_state(1, 8, koe, icon_turb_initial=initial_column)
    np.testing.assert_array_equal(phys.qc_sgs, np.zeros((1, 4, 8)))
    payload = {"physstate_icon_turb_state": phys.icon_turb_state}

    restored = init_physics_state(1, 8, cfg, icon_checkpoint=payload)
    np.testing.assert_array_equal(restored.icon_turb_state, phys.icon_turb_state)
    np.testing.assert_array_equal(restored.qc_sgs, np.zeros((1, 1, 1)))

    with pytest.raises(ValueError, match="missing carry"):
        init_physics_state(1, 8, koe, icon_checkpoint=payload)
    for wrong_shape in ((1, 8), (1, 1, 1), (1, 4, 7)):
        payload["physstate_qc_sgs"] = jnp.ones(wrong_shape)
        with pytest.raises(ValueError, match="four profiles"):
            init_physics_state(1, 8, koe, icon_checkpoint=payload)
        for without_koe in (default, cfg):
            restored = init_physics_state(1, 8, without_koe, icon_checkpoint=payload)
            np.testing.assert_array_equal(restored.qc_sgs, np.zeros((1, 1, 1)))

    profiles = jnp.arange(32.).reshape(1, 4, 8)
    payload["physstate_qc_sgs"] = profiles
    restored = init_physics_state(1, 8, koe, icon_checkpoint=payload)
    np.testing.assert_array_equal(restored.icon_turb_state, phys.icon_turb_state)
    np.testing.assert_array_equal(restored.qc_sgs, profiles)
    with pytest.raises(ValueError, match=r"PhysicsState.qc_sgs update changed shape"):
        update_physics_state(restored, {"qc_sgs": profiles[:, 0, :]})
    with pytest.raises(ValueError, match=r"PhysicsState.icon_turb_state update changed shape"):
        update_physics_state(restored, {"icon_turb_state": jnp.zeros((1, 1, 1))})


def test_gwd_captures_only_orographic_acceleration(monkeypatch, initial_column):
    from legoesm.atmosphere.physics.gravity_wave_drag import integration as gwd
    from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
    from legoesm.atmosphere.physics.gravity_wave_drag.output import GWDOutput

    col = initial_column.column

    def backend(config):
        # Distinct nonzero components so forwarding total GWD fails.
        scale = -2e-4 if config.scheme == "lindzen" else -5e-4
        output = GWDOutput(
            col.u * scale, col.v * scale, jnp.zeros_like(col.u), jnp.zeros_like(col.u[:, 0]))
        return config.scheme, lambda *args, **kwargs: output, None

    monkeypatch.setattr(gwd, "get_gwd_fn", backend)
    cfg = GravityWaveDragConfig(scheme="lindzen+rayleigh")
    out, spectrum = gwd._combined_gwd(
        col.u, col.v, col.temperature, col.p_full, col.p_half, col.z_full, col.z_half,
        col.rho, jnp.zeros(1), 60., cfg, None)
    ps = init_physics_state(
        1, 8, PhysicsConfig(turbulence=TurbulenceConfig(scheme="icon_turb")),
        icon_turb_initial=initial_column,
    )
    old = ps.icon_turb_state
    updates = gwd._gwd_carry_with_icon_sso(ps, cfg.scheme, out, spectrum)
    new = update_physics_state(ps, updates).icon_turb_state
    np.testing.assert_array_equal(new[:, 5, :-1], -2e-4 * col.u)
    np.testing.assert_array_equal(new[:, 6, :-1], -2e-4 * col.v)
    np.testing.assert_array_equal(new[:, :5], old[:, :5])
    np.testing.assert_array_equal(new[:, 7:], old[:, 7:])
    assert bool(jnp.all(out.du_dt != new[:, 5, :-1]))


def _kinematics_sample(cfg, deformation):
    # Unequal height weights exercise interpolation in height, not an average.
    z = jnp.array([[3., 1.]])
    zh = jnp.array([[4., 1.5, 0.]])
    return icon_half_level_kinematics(cfg, deformation, jnp.array([[4., 2.]]),
                                      z, zh, jnp.array([3000.]))


def test_h3_hard_interpolates_magnitude_then_squares():
    cfg = IconTurbConfig(positive_part_rel_width=0.)
    hdef2, hdiv = _kinematics_sample(cfg, jnp.array([[1., 9.]]))
    np.testing.assert_array_equal(hdef2, [[0., 6.25, 0.]])
    np.testing.assert_array_equal(hdiv, [[0., 2.5, 0.]])


def test_h3_smooth_gap():
    cfg = IconTurbConfig()
    band = cfg.positive_part_rel_width * (cfg.vel_min / 3000.) ** 2
    fractions = jnp.array([[0.25, 0.5], [0., 2.], [2., 3.]])
    hard = _kinematics_sample(cfg._replace(positive_part_rel_width=0.), band * fractions)[0]
    smooth = _kinematics_sample(cfg, band * fractions)[0]
    # Gap divided by band, per column. First column lies inside the bridge.
    # The second has a zero and an above-band value. The third is all exact.
    expected = [(0.25 * 0.1328125 + 0.75 * 0.4375) ** 2
                - (0.25 * np.sqrt(0.25) + 0.75 * np.sqrt(0.5)) ** 2, 0., 0.]
    np.testing.assert_allclose((smooth - hard)[:, 1] / band, expected, rtol=1e-6, atol=1e-12)


def test_h3_smooth_gradient():
    cfg = IconTurbConfig()
    band = cfg.positive_part_rel_width * (cfg.vel_min / 3000.) ** 2

    def evaluate(x):
        return _kinematics_sample(cfg, band * x)[0][0, 1] / band

    deformation = jnp.array([[0.25, 0.5]])
    check_grads(evaluate, (deformation,), order=2)
    assert bool(jnp.all(jax.grad(evaluate)(deformation) > 0))


@pytest.fixture
def column_step(initial_column):
    cfg = IconTurbConfig()
    col, surface, l_hori, k1500m, dt = initial_column
    carry = initialize_icon_turb(cfg, initial_column)
    # The closed QC upper interface is exercised by a gradient spanning it.
    col = col._replace(q_c=jnp.array([[0., 0.001, 0.0003, 0., 0.001, 0., 0., 0.]]))
    shflx = jnp.array([15.])
    evap = jnp.array([6e-5])
    flux = (jnp.array([-0.08]), jnp.array([0.03]), shflx,
            jnp.array([147.]), jnp.array([0.25]))

    def step(column, flux=flux, evap=evap):
        return icon_turb_turbulence(
            cfg, column, surface, carry, dt=dt, l_hori=l_hori, k1500m=k1500m,
            kstart_cloud=3, hdef2=jnp.full_like(col.u, 1e-10),
            hdiv=jnp.full_like(col.u, 1e-6), surface_flux=flux, evap=evap,
        )

    return col, flux, evap, dt, step


def test_icon_column_budgets_and_jit(column_step, monkeypatch):
    from legoesm.atmosphere.physics.turbulence import icon_turb

    col, flux, evap, dt, step = column_step
    turbdiff = icon_turb.turbdiff
    diagnosis = []

    def capture_diffusion(*args, **kwargs):
        output = turbdiff(*args, **kwargs)
        diagnosis.append(output.rcld)
        return output

    with monkeypatch.context() as patch:
        patch.setattr(icon_turb, "turbdiff", capture_diffusion)
        result = step(col)
    assert len(diagnosis) == 1
    assert bool(jnp.any(diagnosis[0][:, 1:] != diagnosis[0][:, :-1]))
    np.testing.assert_array_equal(result[0].sdss, diagnosis[0])
    for eager, compiled in zip(jax.tree.leaves(result), jax.tree.leaves(jax.jit(step)(col))):
        assert bool(jnp.all(jnp.isfinite(eager)))
        np.testing.assert_allclose(compiled, eager, atol=1e-12, rtol=1e-10)

    out, _ = result
    mass = col.layer_mass
    integrate = lambda x: jnp.sum(mass * x, axis=-1)  # noqa: E731
    np.testing.assert_allclose(integrate(out.dq_v_dt + out.dq_c_dt), evap, rtol=1e-12)
    np.testing.assert_array_equal(out.dq_c_dt[:, :2], 0)
    assert bool(jnp.any(out.dq_c_dt[:, 2:] != 0))
    np.testing.assert_allclose(integrate(out.du_dt), flux[0], rtol=1e-12)
    np.testing.assert_allclose(integrate(out.dv_dt), flux[1], rtol=1e-12)
    u_mid = col.u + 0.5 * dt * out.du_dt
    v_mid = col.v + 0.5 * dt * out.dv_dt
    energy = (constants.c_pd * out.dT_dt + constants.L_v * out.dq_v_dt
              + u_mid * out.du_dt + v_mid * out.dv_dt)
    expected = flux[2] + flux[3]
    np.testing.assert_allclose(integrate(energy), expected, rtol=1e-12)
    assert out.cloud_fraction is None
    assert out.sdss.shape == col.p_half.shape


def test_interior_stress_work_is_mass_weighted(initial_column):
    col = initial_column.column
    col = jax.tree.map(lambda x: x[:, :2], col)._replace(
        p_half=col.p_half[:, :3], z_half=col.z_half[:, :3])
    ones = jnp.ones_like(col.p_half)
    diffusion = SimpleNamespace(rhon=ones, tkvm=ones, tkvh=jnp.zeros_like(ones))
    zero = jnp.zeros_like(col.u[:, 0])
    out = host_vertdiff(IconTurbConfig(), col, diffusion, initial_column.dt, 1, 1,
                        shflx=zero, evap=zero, tau_x=zero, tau_y=zero)
    assert col.layer_mass[0, 0] != col.layer_mass[0, 1]
    assert out.dT_dt[0, 0] > 0
    np.testing.assert_array_equal(out.dT_dt[:, 0], out.dT_dt[:, 1])


def test_icon_column_second_derivatives(column_step):
    col, flux, evap, _, step = column_step

    def evaluate(x):
        changed = col._replace(u=col.u + x[0] * col.z_full / 1000,
                               temperature=col.temperature + x[1])
        out, packed = step(changed, flux, evap)
        return jnp.sum(out.dT_dt) + jnp.sum(out.Km) + jnp.sum(packed[:, 4])

    evaluate = jax.jit(evaluate)
    check_grads(evaluate, (jnp.zeros(2),), order=2, eps=1e-6, atol=1e-5, rtol=1e-5)


def test_closed_cloud_liquid_solve_second_derivatives(column_step):
    col, _, _, dt, _ = column_step
    zero = jnp.zeros_like(col.u[:, 0])
    one = jnp.ones_like(col.p_half)

    def evaluate(x):
        column = col._replace(q_c=col.q_c.at[0, 3].add(x[0] * col.q_c[0, 4]))
        diffusion = SimpleNamespace(rhon=one, tkvm=one, tkvh=one * (1. + x[1]))
        out = host_vertdiff(IconTurbConfig(), column, diffusion, dt, 1, 3,
                            shflx=zero, evap=zero, tau_x=zero, tau_y=zero)
        return out.dq_c_dt[0, 3] * 1e6

    probe = jnp.zeros(2)
    evaluate = jax.jit(evaluate)
    assert abs(float(jax.grad(evaluate)(probe)[0])) > 1e-5
    assert abs(float(jax.hessian(evaluate)(probe)[0, 1])) > 1e-5
    check_grads(evaluate, (probe,), order=2, eps=1e-6, atol=1e-5, rtol=1e-5)


def test_surface_stress_work_heats_only_the_lowest_layer(initial_column):
    col = initial_column.column
    zero = jnp.zeros_like(col.u[:, 0])
    diffusion = SimpleNamespace(rhon=jnp.ones_like(col.p_half),
                                tkvm=jnp.zeros_like(col.p_half),
                                tkvh=jnp.zeros_like(col.p_half))
    tau_x = jnp.full_like(zero, -0.08)
    tau_y = jnp.full_like(zero, 0.03)
    dt = initial_column.dt
    out = host_vertdiff(IconTurbConfig(), col, diffusion, dt, 1, 1,
                        shflx=zero, evap=zero, tau_x=tau_x, tau_y=tau_y)
    u_mid = col.u[:, -1] + 0.5 * dt * out.du_dt[:, -1]
    v_mid = col.v[:, -1] + 0.5 * dt * out.dv_dt[:, -1]
    assert bool(jnp.all(tau_x * u_mid + tau_y * v_mid < 0))
    np.testing.assert_array_equal(out.dT_dt[:, :-1], 0.)
    np.testing.assert_allclose(
        constants.c_pd * col.layer_mass[:, -1] * out.dT_dt[:, -1],
        -(tau_x * u_mid + tau_y * v_mid), rtol=1e-12)


def test_icon_surface_requires_sea_ice_and_land_topography(initial_column):
    from legoesm.atmosphere.physics.turbulence.icon_turb import IconTurbLaneConfig

    surface = initial_column.surface
    grid = SimpleNamespace(lat=jnp.zeros(1))
    cfg = IconTurbLaneConfig(l_hori=3000.)
    with pytest.raises(ValueError, match="sea_ice_frac"):
        icon_turb_surface(cfg, grid, surface.T_sfc, surface.q_sfc,
                          land_frac=jnp.zeros(1))
    forcing = {"sea_ice_frac": jnp.zeros(1)}
    with pytest.raises(ValueError, match="subgrid_topo_stddev"):
        icon_turb_surface(cfg, grid, surface.T_sfc, surface.q_sfc,
                          land_frac=jnp.ones(1), forcing=forcing)
    grid.subgrid_topo_stddev = jnp.full(1, 30.)
    result, _ = icon_turb_surface(cfg, grid, surface.T_sfc, surface.q_sfc,
                                 land_frac=jnp.ones(1), forcing=forcing)
    assert float(result.l_pat[0]) > 0.


@pytest.mark.parametrize("host", ["hydrostatic", "mpas"])
def test_icon_surface_saturation_uses_surface_pressure(host, initial_column, monkeypatch):
    from legoesm.atmosphere.physics.turbulence import icon_turb
    from legoesm.atmosphere.physics.turbulence.integration import (
        icon_hydrostatic_initial_inputs,
        make_turbulence_physics,
    )
    from legoesm.core.field import Field
    from legoesm.thermo import saturation_specific_humidity

    col, surface, l_hori, _, dt = initial_column
    p_s = col.p_half[:, -1]
    q_sat = saturation_specific_humidity(surface.T_sfc, p_s)
    q_sat_lowest = saturation_specific_humidity(surface.T_sfc, col.p_full[:, -1])
    assert bool(jnp.all(q_sat_lowest > q_sat))
    coord = SimpleNamespace(
        n_levels=col.temperature.shape[-1], pressure_at_full=lambda _: col.p_full,
        pressure_at_half=lambda _: col.p_half, reference_z_half=col.z_half[0],
    )
    state = SimpleNamespace(
        u=Field(col.u, dims=("cell", "level")), v=Field(col.v, dims=("cell", "level")),
        T=Field(col.temperature, dims=("cell", "level")),
        p_s=Field(p_s, dims=("cell",)), phis=Field(jnp.zeros_like(p_s), dims=("cell",)),
        tracers={"q_v": col.q_v, "q_c": col.q_c},
    )
    grid = SimpleNamespace(lat=jnp.zeros_like(p_s), grid_area=l_hori ** 2)
    forcing = {
        "T_sfc": surface.T_sfc, "sea_ice_frac": surface.sea_ice_frac,
        icon_turb.ICON_TURB_KINEMATICS: (jnp.zeros_like(col.u), jnp.zeros_like(col.u)),
    }
    cfg = TurbulenceConfig(scheme="icon_turb")
    initial = icon_hydrostatic_initial_inputs(
        cfg, state, grid, coord, dt, T_sfc=surface.T_sfc,
        land_frac=surface.land_frac, forcing=forcing)
    np.testing.assert_array_equal(initial.surface.q_sfc, q_sat)
    phys = init_physics_state(p_s.size, coord.n_levels, PhysicsConfig(turbulence=cfg),
                              icon_turb_initial=initial)
    received = []
    column_step = icon_turb.icon_turb_column_step

    def capture(config, column, sfc, *args, **kwargs):
        received.append(sfc.q_sfc)
        return column_step(config, column, sfc, *args, **kwargs)

    monkeypatch.setattr(icon_turb, "icon_turb_column_step", capture)
    turbulence = make_turbulence_physics(cfg, host, dt, f_land=surface.land_frac)
    turbulence(state, grid, coord, phys_state=phys, forcing=forcing)
    assert len(received) == 1
    np.testing.assert_array_equal(received[0], q_sat)


@pytest.mark.parametrize(("model_type", "kwargs", "micro", "error", "match"), [
    ("nonhydrostatic", {}, "none", NotImplementedError, "discards PhysicsState"),
    ("spectral_pe", {"need_rad": False}, "none", NotImplementedError, "held radiative heating"),
    ("mpas", {"physics_cadence": "write"}, "none", ValueError, "hold non-radiative"),
    ("mpas", {"cld_macmic_num_steps": 2}, "none", ValueError, "cld_macmic_num_steps=1"),
    ("mpas", {}, "ifs_cloudsc", ValueError, "ifs_cloudsc"),
])
def test_icon_koe_refuses_unwired_combined_paths(model_type, kwargs, micro, error, match):
    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig

    config = PhysicsConfig(
        turbulence=TurbulenceConfig(scheme="icon_turb"),
        radiation=RadiationConfig(scheme="rrtmgp", cloud_scheme="icon_koe",
                                  rrtmgp=RRTMGPConfig(include_clouds=True)),
        microphysics=MicrophysicsConfig(scheme=micro),
    )
    with pytest.raises(error, match=match):
        make_physics(config, model_type=model_type, dt=60., **kwargs)


def test_icon_koe_requires_plume_from_mapped_convection(initial_column, monkeypatch):
    from legoesm.atmosphere.physics import combined
    from legoesm.atmosphere.physics.clouds import icon_cloud_cover
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
    from legoesm.atmosphere.physics.turbulence.icon_turb import ICON_TURB_KINEMATICS
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState

    col, surface, l_hori, _, dt = initial_column
    ncol, nlev = col.temperature.shape
    p_s = col.p_half[:, -1]
    coord = SimpleNamespace(
        n_levels=nlev, pressure_at_full=lambda _: col.p_full,
        pressure_at_half=lambda _: col.p_half, reference_z_half=col.z_half[0],
    )
    state = HydrostaticState(
        u=Field(col.u, dims=("cell", "level")), v=Field(col.v, dims=("cell", "level")),
        T=Field(col.temperature, dims=("cell", "level")),
        p_s=Field(p_s, dims=("cell",)), phis=Field(jnp.zeros_like(p_s), dims=("cell",)),
        tracers={name: Field(q, dims=("cell", "level"))
                 for name, q in (("q_v", col.q_v), ("q_c", col.q_c))},
    )
    grid = SimpleNamespace(lat=jnp.zeros_like(p_s), grid_area=l_hori ** 2)
    forcing = {
        "T_sfc": surface.T_sfc, "sea_ice_frac": surface.sea_ice_frac,
        ICON_TURB_KINEMATICS: (jnp.zeros_like(col.u), jnp.zeros_like(col.u)),
    }
    config = PhysicsConfig(
        turbulence=TurbulenceConfig(scheme="icon_turb"),
        radiation=RadiationConfig(scheme="rrtmgp", cloud_scheme="icon_koe",
                                  rrtmgp=RRTMGPConfig(include_clouds=True)),
        convection=ConvectionConfig(scheme="bechtold"),
    )
    original = combined.make_convection_physics

    def build_without_plume(*args, **kwargs):
        return original(*args, **{**kwargs, "icon_koe": False})

    def unexpected_koe(*args, **kwargs):
        pytest.fail("KOE ran without the Bechtold plume")

    monkeypatch.setattr(combined, "make_convection_physics", build_without_plume)
    monkeypatch.setattr(icon_cloud_cover, "run_icon_koe", unexpected_koe)
    phys = init_physics_state(ncol, nlev, config, icon_turb_initial=initial_column)
    step = make_physics(config, model_type="mpas", dt=dt, f_land=surface.land_frac)
    with pytest.raises(ValueError, match="ICON KOE requires.*plume"):
        step(state, grid, coord, phys_state=phys, forcing=forcing)


def test_icon_refuses_stateless_nonhydrostatic_cdgrid():
    from legoesm.atmosphere.physics.turbulence.integration import make_turbulence_physics

    with pytest.raises(NotImplementedError, match="persists PhysicsState"):
        make_turbulence_physics(TurbulenceConfig(scheme="icon_turb"), "nonhydrostatic")
