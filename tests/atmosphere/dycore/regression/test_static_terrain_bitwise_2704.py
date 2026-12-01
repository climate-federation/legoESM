"""Static terrain stays bitwise static through one multi-stage RK step (#2704).

SSP-RK stage combinations (e.g. SSP-RK3's (1/3)x + (2/3)x) are not exact in
floating point, so a zero-tendency leaf moved by 1-9 ULP per step (measured on
every lane below, fp64 and fp32) and, where the dynamics read the terrain, fed
that drift back into the prognostics.  Each lane now gives every stage the
step's input terrain and returns the input bytes.  Classical RK4 rows are a
control: its ``x + c*0`` updates were already exact.

Lat-lon C-grid PE (the original #2704 lane) is covered by its restart test in
``test_latlon_cgrid_column.py``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.field import Field

SSP = ["ssp_rk3", "ssp_rk3_scan", "ssp_rk34", "ssp_rk54", "ssp_rk54_scan"]
RK = SSP + ["rk4"]


def _mountain(lat, lon, h0):
    """Smooth isolated mountain height [m] centred at (30N, 270E)."""
    r = jnp.arccos(jnp.clip(jnp.sin(np.pi / 6) * jnp.sin(lat)
                            + jnp.cos(np.pi / 6) * jnp.cos(lat)
                            * jnp.cos(lon - 1.5 * np.pi), -1.0, 1.0))
    return h0 * jnp.exp(-(r / 0.4) ** 2)


def _to32(tree):
    def c(x):
        x = jnp.asarray(x)
        if jnp.iscomplexobj(x):
            return x.astype(jnp.complex64)
        if jnp.issubdtype(x.dtype, jnp.floating):
            return x.astype(jnp.float32)
        return x
    return jax.tree.map(c, tree)


# Each builder returns (step(state) -> state, state0, terrain getter, setter, model).

def _latlon_sw(integ):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        CGridLatLonShallowWaterConfig, CGridLatLonShallowWaterModel,
        williamson_test5_cgrid)
    grid = create_latlon_grid(24, 48)
    m = CGridLatLonShallowWaterModel(
        grid, CGridLatLonShallowWaterConfig(time_integrator=integ), dt=300.0)
    return (lambda s: m.step(s, 300.0), williamson_test5_cgrid(grid),
            lambda s: s.h_s, lambda s, t: s._replace(h_s=t), m)


def _mpas_sw(integ):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.core.state import MPASShallowWaterState
    from legoesm.atmosphere.dynamics.gcm.shallow_water_mpas import (
        MPASShallowWaterConfig, MPASShallowWaterModel)
    mesh = create_voronoi_mesh(3, lloyd_iterations=3)
    hs = _mountain(mesh.latCell, mesh.lonCell, 2000.0)
    u = 5.0 * jax.random.normal(jax.random.PRNGKey(0), (mesh.nEdges,))
    s0 = MPASShallowWaterState(
        h=Field(data=5000.0 - hs, name="h", dims=("nCells",), units="m"),
        u=Field(data=u, name="u", dims=("nEdges",), units="m/s"),
        h_s=Field(data=hs, name="h_s", dims=("nCells",), units="m"))
    m = MPASShallowWaterModel(mesh, MPASShallowWaterConfig(time_integrator=integ))
    return (lambda s: m.step(s, 300.0), s0,
            lambda s: s.h_s.data, lambda s, t: s._replace(h_s=s.h_s.replace(data=t)), m)


def _mpas_pe(integ):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.core.state import MPASHydrostaticState
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    mesh = create_voronoi_mesh(3, lloyd_iterations=3)
    nl = 5
    zs = _mountain(mesh.latCell, mesh.lonCell, 2000.0)
    u = jax.random.normal(jax.random.PRNGKey(1), (mesh.nEdges, nl))
    s0 = MPASHydrostaticState(
        u=Field(data=u, name="u", dims=("nEdges", "nlev"), units="m/s"),
        T=Field(data=jnp.full((mesh.nCells, nl), 250.0), name="T",
                dims=("nCells", "nlev"), units="K"),
        p_s=Field(data=constants.p_ref * jnp.exp(-zs / 7300.0), name="p_s",
                  dims=("nCells",), units="Pa"),
        phis=Field(data=constants.g * zs, name="phis", dims=("nCells",),
                   units="m2/s2"))
    m = MPASPrimitiveEquationModel(
        mesh, create_sigma_coordinate(nl),
        MPASPrimitiveEquationConfig(time_integrator=integ))
    return (lambda s: m.step(s, 120.0), s0,
            lambda s: s.phis.data, lambda s, t: s._replace(phis=s.phis.replace(data=t)), m)


def _mpas_nh(integ):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.grids.vertical import (create_height_coordinate,
                                        compute_terrain_metric)
    from legoesm.core.state import MPASNonHydrostaticState
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig, MPASCompressibleEulerModel)
    mesh = create_voronoi_mesh(2, lloyd_iterations=5)
    nl = 5
    hc = create_height_coordinate(nl, 30000.0)
    zs = _mountain(mesh.latCell, mesh.lonCell, 500.0)
    k1, k2 = jax.random.split(jax.random.PRNGKey(2))
    z = lambda *sh: jnp.zeros(sh)  # noqa: E731
    s0 = MPASNonHydrostaticState(
        u=Field(data=jax.random.normal(k1, (mesh.nEdges, nl)), name="u",
                dims=("nEdges", "nlev"), units="m/s"),
        w=Field(data=z(mesh.nCells, nl + 1), name="w",
                dims=("nCells", "nlev_half"), units="m/s"),
        theta_prime=Field(data=0.5 * jax.random.normal(k2, (mesh.nCells, nl)),
                          name="theta_prime", dims=("nCells", "nlev"), units="K"),
        rho_prime=Field(data=z(mesh.nCells, nl), name="rho_prime",
                        dims=("nCells", "nlev"), units="kg/m3"),
        phis=Field(data=constants.g * zs, name="phis", dims=("nCells",),
                   units="m2/s2"),
        tracers=Field(data=z(mesh.nCells, nl, 0), name="tracers",
                      dims=("nCells", "nlev", "tracer"), units="kg/kg"))
    m = MPASCompressibleEulerModel(
        mesh, hc, compute_terrain_metric(zs, hc), MPASCompressibleEulerConfig(
            nu_del2=1e4, n_acoustic_substeps=4, outer_integrator=integ))
    return (lambda s: m.step(s, 5.0), s0,
            lambda s: s.phis.data, lambda s, t: s._replace(phis=s.phis.replace(data=t)), m)


def _spectral_pe(integ):
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralPEConfig, SpectralPrimitiveEquationModel,
        isothermal_rest_state_spectral)
    grid = create_gaussian_grid(10, allow_unsupported_backend=True)
    sig = create_sigma_coordinate(5)
    s0 = isothermal_rest_state_spectral(
        grid, sig, phis=constants.g * _mountain(grid.lat2d, grid.lon2d, 2000.0))
    kw = (dict(time_integrator="ssp_rk3", semi_implicit=True)
          if integ == "semi_implicit" else dict(time_integrator=integ))
    m = SpectralPrimitiveEquationModel(grid, sig, SpectralPEConfig(**kw),
                                       allow_unsupported_backend=True)
    return (lambda s: m.step(s, 300.0), s0, lambda s: s.phis_hat.data,
            lambda s, t: s._replace(phis_hat=s.phis_hat.replace(data=t)), m)


def _spectral_sw(integ):
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.atmosphere.dynamics.gcm.spectral_sw import (
        SpectralSWConfig, SpectralShallowWaterModel, williamson_test5_spectral)
    grid = create_gaussian_grid(21, allow_unsupported_backend=True)
    m = SpectralShallowWaterModel(
        grid, SpectralSWConfig(time_integrator=integ, dealiasing_fraction=0.667),
        allow_unsupported_backend=True)
    return (lambda s: m.step(s, 300.0), williamson_test5_spectral(grid),
            lambda s: s.phis_hat.data,
            lambda s, t: s._replace(phis_hat=s.phis_hat.replace(data=t)), m)


def _spectral_nh(integ):
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        SpectralCompressibleEulerModel, SpectralNHConfig,
        dcmip25_tc2_init_spectral)
    grid = create_gaussian_grid(10, allow_unsupported_backend=True)
    s0, hc, tm = dcmip25_tc2_init_spectral(grid, n_levels=10)
    m = SpectralCompressibleEulerModel(grid, hc, tm, SpectralNHConfig(),
                                       allow_unsupported_backend=True)
    return (lambda s: m.step(s, 2.0), s0, lambda s: s.phis_hat.data,
            lambda s, t: s._replace(phis_hat=s.phis_hat.replace(data=t)), m)


LANES = {
    "latlon_sw": (_latlon_sw, RK),
    "mpas_sw": (_mpas_sw, RK),
    "mpas_pe": (_mpas_pe, RK),
    "mpas_nh": (_mpas_nh, ["ssp_rk3", "ssp_rk34", "ssp_rk54"]),
    "spectral_pe": (_spectral_pe, RK + ["semi_implicit"]),
    "spectral_sw": (_spectral_sw, RK),
    "spectral_nh": (_spectral_nh, ["ssp_rk3"]),   # split-explicit outer RK3
}
# lanes whose dynamics read the terrain (the NH lanes read a terrain metric)
FEEDS_DYNAMICS = ("latlon_sw", "mpas_sw", "mpas_pe", "spectral_pe", "spectral_sw")

CASES = [pytest.param(lane, integ, prec, id=f"{lane}-{integ}-{prec}")
         for lane, (_, integs) in LANES.items()
         for integ in integs for prec in ("fp64", "fp32")]


@pytest.mark.parametrize("lane,integ,prec", CASES)
def test_one_step_keeps_terrain_bitwise(lane, integ, prec):
    if not jax.config.jax_enable_x64:
        pytest.skip("needs JAX_ENABLE_X64=1 (fp32 arm = fp32 state under x64)")
    if prec == "fp32" and lane.startswith("spectral") and integ == "ssp_rk54_scan":
        # pre-existing, separate defect: the fp64 spectral tendency exceeds
        # the complex64 scan carry and the integrator refuses (TypeError)
        pytest.skip("spectral fp32 + ssp_rk54_scan refused upstream of #2704")
    step, s0, get_t, _, _ = LANES[lane][0](integ)
    if prec == "fp32":
        s0 = _to32(s0)
    t0 = np.asarray(get_t(s0))
    t1 = np.asarray(get_t(step(s0)))
    assert t1.dtype == t0.dtype and t1.shape == t0.shape
    assert t1.tobytes() == t0.tobytes(), (
        f"{lane}/{integ}/{prec}: static terrain moved in "
        f"{int(np.sum(t1 != t0))}/{t0.size} cells")


@pytest.mark.parametrize("lane", FEEDS_DYNAMICS)
def test_gradient_wrt_input_terrain_still_flows(lane):
    """The pin feeds the INPUT terrain to every stage, so d(prognostics)/
    d(terrain) is still carried through the dynamics."""
    if not jax.config.jax_enable_x64:
        pytest.skip("needs JAX_ENABLE_X64=1")
    step, s0, get_t, set_t, _ = LANES[lane][0]("ssp_rk3")

    def loss(t):
        out = set_t(step(set_t(s0, t)), jnp.zeros_like(t))   # drop the terrain leaf
        return sum(jnp.sum(jnp.abs(x) ** 2) for x in jax.tree.leaves(out))

    g = np.asarray(jax.grad(loss)(get_t(s0)))
    assert np.all(np.isfinite(g)) and np.max(np.abs(g)) > 0.0
