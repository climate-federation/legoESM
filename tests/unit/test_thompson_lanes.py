"""``microphysics: thompson`` runs on every global lane the user guide names.

The scheme reads the vertical velocity.  Hybrid levels take it from the dycore's own
pressure velocity; before, plain ``thompson`` stopped there at the first step.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import integration as MI
from legoesm.atmosphere.physics.microphysics import thompson as TA
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
from legoesm.driver.model_driver import ModelDriver

LANES = {
    "mpas": (dict(grid_type="mpas", resolution=3), dict(discretization="mpas")),
    "latlon": (dict(grid_type="latlon", resolution=8), dict(discretization="latlon_cgrid")),
    "latlon_2_devices": (dict(grid_type="latlon", resolution=8), dict(discretization="latlon_cgrid")),
    "latlon_column": (dict(grid_type="latlon", resolution=8), dict(discretization="latlon_cgrid", column_lane=True)),
    "gaussian": (dict(grid_type="gaussian", resolution=8), dict(discretization="spectral", energy_fixer=False)),
    "gaussian_column": (dict(grid_type="gaussian", resolution=8), dict(discretization="spectral", column_lane=True)),
    "cube": (dict(grid_type="cubed_sphere", resolution=8), dict(discretization="fv3_duo", column_lane=True)),
}


@pytest.mark.parametrize("lane, coord", [
    ("mpas", "hybrid"), ("mpas", "sigma"), ("cube", "hybrid"), ("latlon", "hybrid"), ("latlon", "sigma"),
    ("latlon_column", "hybrid"), ("latlon_column", "sigma"),
    ("gaussian", "sigma"), ("gaussian", "hybrid"), ("gaussian_column", "sigma"), ("gaussian_column", "hybrid"),
    pytest.param("latlon_2_devices", "hybrid", marks=pytest.mark.skipif(
        jax.device_count() < 2, reason="needs XLA_FLAGS=--xla_force_host_platform_device_count=2"))])
def test_thompson_runs_and_reads_the_vertical_velocity(lane, coord, tmp_path, monkeypatch):
    seen = []
    step = TA.thompson_wrf_step

    def spy(*args, **kw):
        jax.debug.callback(lambda x: seen.append(np.asarray(x)), args[3])
        return step(*args, **kw)

    monkeypatch.setattr(TA, "thompson_wrf_step", spy)
    grid, dycore = LANES[lane]
    if coord == "sigma" and lane == "mpas":
        dycore = {**dycore, "vertical_form": "sb81_theta"}
    driver = ModelDriver(ExperimentConfig(
        grid=GridConfig(**grid, nlev=10, vertical_coord=coord),
        dycore=DycoreConfig(model_type="hydrostatic", dt=300.0, **dycore),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0),
        days=1201.0 / 86400.0, dataset="analytical", distributed=False,
        n_devices=2 if "2_devices" in lane else 1, enable_latlon_spmd="2_devices" in lane,
        turbulence="none", radiation="gray", convection="none", microphysics="thompson",
        gravity_wave_drag="none", cloud_scheme="none", precision="fp64"), output_dir=str(tmp_path))
    driver.setup()
    assert driver.run() == "COMPLETED"
    jax.effects_barrier()
    assert seen and all(np.isfinite(w).all() for w in seen)
    assert 0.0 < np.abs(seen[-1]).max() < 5.0
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(driver.state))


@pytest.mark.parametrize("coord", ["hybrid", "sigma"])
@pytest.mark.parametrize("lane, form", [
    ("mpas", "auto"), ("latlon", "auto"), ("latlon", "sb81_theta"), ("latlon", "legacy"), ("gaussian", "auto"),
    ("cube", "auto")])
def test_pressure_velocity_is_the_material_derivative(lane, form, coord, tmp_path):
    """A solid-body rotation carries a surface-pressure wave along: a parcel keeps its
    pressure, so omega = 0.  Without v . grad p it is -v . grad p, up to 0.06 Pa/s here."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as LL
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import spectral_host_omega, spectral_pe_to_grid
    from legoesm.grids.gaussian import sh_analysis_3d
    grid_kw, dycore = LANES[lane]
    grid_kw = {**grid_kw, "resolution": {"mpas": 4, "latlon": 32, "gaussian": 21, "cube": 16}[lane]}
    dycore = {**dycore, "vertical_form": form}
    if lane == "cube" and coord == "sigma":
        pytest.skip("the cube's column lane has FV3's hybrid levels")
    if coord == "sigma" and lane == "mpas":
        dycore = {**dycore, "vertical_form": "sb81_theta"}
    driver = ModelDriver(ExperimentConfig(
        grid=GridConfig(**grid_kw, nlev=10, vertical_coord=coord),
        dycore=DycoreConfig(model_type="hydrostatic", dt=300.0, **dycore),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0), dataset="analytical",
        distributed=False, n_devices=1, turbulence="none", radiation="none", convection="none",
        microphysics="thompson", gravity_wave_drag="none", cloud_scheme="none", precision="fp64"),
        output_dir=str(tmp_path))
    driver.setup()
    state, g, sigma, U = driver.state, driver.grid, driver.sigma, 40.0
    wave = lambda lat, lon: 1.0e5 * (1.0 + 0.05 * jnp.cos(lat) ** 2 * jnp.cos(2.0 * lon))  # noqa: E731
    if lane == "mpas":
        wind = U * jnp.cos(g.latEdge) * jnp.cos(g.angleEdge)
        state = state._replace(
            p_s=state.p_s.replace(data=wave(g.latCell, g.lonCell)),
            u=state.u.replace(data=jnp.broadcast_to(wind[:, None], state.u.data.shape)))
        p_s = state.p_s.data
        T = state.T.data
        w = MI._hydrostatic_w_for_thompson(
            state, g, sigma, None, T, sigma.pressure_at_full(p_s), jnp.zeros_like(T), *T.shape)
        omega = -w * constants.g * sigma.pressure_at_full(p_s) / (constants.R_d * T)
    elif lane == "latlon":
        p_s = wave(g.lat2d, g.lon2d)
        cell = driver.model  # the state on faces, from its cell-centre form
        hs = LL.cgrid_to_hydrostatic(LL.facewind_to_cgrid(state), g) if hasattr(state, "u_face") else state
        shape = hs.u.data.shape
        hs = hs._replace(p_s=hs.p_s.replace(data=p_s), v=hs.v.replace(data=jnp.zeros(shape)),
                         u=hs.u.replace(data=jnp.broadcast_to(U * jnp.cos(g.lat2d)[..., None], shape)))
        omega = cell.host_pressure_velocity(LL.hydrostatic_to_cgrid(hs, g), 300.0)
    elif lane == "cube":
        # FV3's omga is the pressure tendency of its Lagrangian surfaces, here -v . grad p
        model = driver.model
        mesh, b = model.mesh, model.sigma_coord.B_full
        lat, lon = mesh.latCell, mesh.lonCell
        cols = model._view3(state.native)[0]
        shape = cols.u.data.shape
        cols = cols._replace(
            p_s=cols.p_s.replace(data=wave(lat, lon)), v=cols.v.replace(data=jnp.zeros(shape)),
            u=cols.u.replace(data=jnp.broadcast_to(U * jnp.cos(lat)[:, None], shape)))
        rate = U * 0.05 * 1.0e5 * 2.0 / mesh.radius * jnp.cos(lat) ** 2 * jnp.sin(2.0 * lon)
        n = model.ng
        omga = jnp.pad((b * rate[:, None]).reshape(6, model.n, model.n, -1), ((0, 0), (n, n), (n, n), (0, 0)))
        omega = model._option_pressure_velocity({"omga": omga}, cols)
    else:
        p_s = wave(g.lat2d, g.lon2d)
        vor = jnp.broadcast_to(2.0 * U / g.radius * jnp.sin(g.lat2d)[..., None], (*p_s.shape, 10))
        state = state._replace(
            vor_hat=state.vor_hat.replace(data=sh_analysis_3d(g, vor)),
            div_hat=state.div_hat.replace(data=jnp.zeros_like(state.div_hat.data)),
            lnps_hat=state.lnps_hat.replace(data=sh_analysis_3d(g, jnp.log(p_s)[..., None])[..., 0]))
        omega = spectral_host_omega(state, g, sigma, spectral_pe_to_grid(state, g, sigma))
    advected = U * 0.05 * 1.0e5 * 2.0 / constants.R_earth
    assert float(jnp.max(jnp.abs(omega))) < 0.05 * advected, (float(jnp.max(jnp.abs(omega))), advected)
