"""Shared profile-convection and wind-lift columns."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from legoesm.core.field import Field
from legoesm.core.state import HydrostaticState
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
from legoesm.driver.physics_pipeline import build_physics_pipeline
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.grids.vertical import make_hybrid_levels

NLEV = 8
DT = 600.0


def _make_setup(nlev):
    grid = create_cubed_sphere(4)
    sigma = make_hybrid_levels(nlev)
    s2 = grid.grid_lat.shape
    s3 = (*s2, nlev)
    rng = np.random.default_rng(0)
    # Moist, conditionally unstable tropical-ish column (index -1 = surface)
    Tprof = 300.0 - 60.0 * np.linspace(0, 1, nlev)[::-1]
    T = jnp.asarray(np.broadcast_to(Tprof, s3).copy() + rng.normal(0, 0.3, s3))
    qprof = 18e-3 * np.exp(-3 * np.linspace(0, 1, nlev)[::-1])
    q_v = jnp.asarray(np.broadcast_to(qprof, s3) * (1 + 0.05 * rng.normal(0, 1, s3)))
    u = jnp.asarray(8.0 * np.sin(2 * np.asarray(grid.grid_lon))[..., None]
                    * np.ones(s3))
    v = jnp.asarray(8.0 * np.cos(2 * np.asarray(grid.grid_lat))[..., None]
                    * np.ones(s3))
    fields = dict(
        T=T, p_s=jnp.full(s2, 1.0e5), q_v=q_v,
        q_c=jnp.zeros(s3), q_r=jnp.zeros(s3),
        u=u, v=v,
        sst=jnp.full(s2, 302.0), sic=jnp.zeros(s2),
        lat=jnp.asarray(grid.grid_lat),
        z2=jnp.zeros(s2), z3=jnp.zeros(s3),
    )
    d3 = ("face", "x", "y", "level")
    d2 = ("face", "x", "y")
    state = HydrostaticState(
        u=Field(u, name="u", dims=d3, units="m/s"),
        v=Field(v, name="v", dims=d3, units="m/s"),
        T=Field(T, name="T", dims=d3, units="K"),
        p_s=Field(fields["p_s"], name="p_s", dims=d2, units="Pa"),
        phis=Field(jnp.zeros(s2), name="phis", dims=d2, units="m2/s2"),
        tracers={"q_v": Field(q_v, name="q_v", dims=d3, units="kg/kg")},
    )
    return grid, sigma, fields, state


def _zm_pipeline_land_step(grid, sigma, f, f_land, pblh, enable_cmt=True,
                           turbulence="none", convection="zhang_mcfarlane",
                           gravity_wave_drag="none"):
    """ZM on the PhysicsPipeline with the lane's own land fraction and the
    carried PBL height (no validate_strict: this fixture uses the column-lane
    discretization only to build the pipeline)."""
    config = ExperimentConfig(
        grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="fv3_duo"),
        convection=convection, radiation="none", microphysics="none",
        turbulence=turbulence, gravity_wave_drag=gravity_wave_drag,
    )
    pipe = build_physics_pipeline(grid, sigma, config)
    pipe.f_land = f_land
    if not enable_cmt and convection == "zhang_mcfarlane":
        pipe.convection_config = pipe.convection_config._replace(enable_cmt=False)
    return pipe.physics_step_no_rad(
        f["T"], f["p_s"], f["q_v"], f["q_c"], f["q_r"], None,
        f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
        f["z3"], f["z2"], f["z2"], f["z2"], f["z2"], f["z2"],
        pblh_prev=pblh)


def zm_cmt_latlon_lift_case(polar_filter):
    """Fixture of the #2862 closure test (also drives
    ``scripts/plot/plot_latlon_wind_lift_closure.py``): the 16x32 L8 lat-lon
    model and state and the ZM CMT on-minus-off cell tendencies (fp64)."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, CGridLatLonPrimitiveEquationModel,
        face_to_cell_winds)
    from legoesm.grids.latlon import create_latlon_grid

    nlat, nlon = 16, 32
    grid = create_latlon_grid(nlat, nlon, dtype=jnp.float64)
    sigma = make_hybrid_levels(NLEV)
    model = CGridLatLonPrimitiveEquationModel(
        grid, sigma, dt=DT, config=CGridLatLonPrimitiveEquationConfig(
            use_polar_filter=polar_filter, polar_filter_cutoff_deg=35.9041))
    rng = np.random.default_rng(0)
    s2, s3 = (nlat, nlon), (nlat, nlon, NLEV)
    T = jnp.asarray(np.broadcast_to(300.0 - 60.0 * np.linspace(0, 1, NLEV)[::-1], s3)
                    + rng.normal(0, 0.3, s3))
    q_v = jnp.asarray(np.broadcast_to(18e-3 * np.exp(-3 * np.linspace(0, 1, NLEV)[::-1]), s3)
                      * (1 + 0.05 * rng.normal(0, 1, s3)))
    p_s = jnp.asarray(1.0e5 + 800.0 * rng.normal(0, 1, s2))
    shear = np.linspace(2.0, -0.5, NLEV)
    lat_u = np.asarray(grid.lat)[:, None, None]
    lon_u = (np.arange(nlon + 1) * float(grid.dlon))[None, :, None]
    u_f = jnp.asarray((10 * np.cos(lat_u) + 5 * np.sin(2 * lon_u)) * shear
                      + rng.normal(0, 1.0, (nlat, nlon + 1, NLEV)))
    u_f = u_f.at[:, -1].set(u_f[:, 0])
    v_f = jnp.asarray(4 * np.sin(np.asarray(grid.lon))[None, :, None]
                      * np.cos(np.asarray(grid.lat_v))[:, None, None] * shear[::-1]
                      + rng.normal(0, 1.0, (nlat + 1, nlon, NLEV)))
    v_f = model.wall_v(v_f)
    u_c, v_c = face_to_cell_winds(u_f, v_f)
    config = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=nlat, nlev=NLEV),
        dycore=DycoreConfig(model_type="hydrostatic"),
        convection="zhang_mcfarlane", radiation="none", microphysics="none")
    z2, z3 = jnp.zeros(s2), jnp.zeros(s3)

    def step(cmt):
        pipe = build_physics_pipeline(grid, sigma, config)
        pipe.f_land = jnp.where(jnp.asarray(grid.lon2d) > np.pi, 1.0, 0.0)
        pipe.convection_config = pipe.convection_config._replace(enable_cmt=cmt)
        return pipe.physics_step_no_rad(
            T, p_s, q_v, z3, z3, None, u_c, v_c, jnp.full(s2, 302.0), z2,
            jnp.asarray(grid.lat2d), DT, z3, z2, z2, z2, z2, z2,
            pblh_prev=jnp.full(s2, 3000.0))

    on, off = step(True), step(False)
    return SimpleNamespace(
        grid=grid, sigma=sigma, model=model, u_f=u_f, v_f=v_f, p_s=p_s,
        du=on.du_dt - off.du_dt, dv=on.dv_dt - off.dv_dt,
        heat=constants.c_pd * (on.dT_dt - off.dT_dt))
