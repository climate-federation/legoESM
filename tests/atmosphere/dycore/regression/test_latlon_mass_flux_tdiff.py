"""Lat-lon C-grid A_h temperature diffusion in mass-weighted flux form.

``CGridLatLonPrimitiveEquationConfig.A_h_T_form = "mass_flux"`` (DEFAULT,
user decision 2026-11-28): dT/dt = (1/dp) div(dp_face A_h G) on the model
levels, G the eta-surface face gradient of T or (``A_h_pressure_surfaces``)
the CAM3 pressure-surface gradient.  The dp- and area-weighted global sum of
the tendency telescopes, so the operator conserves sum(c_p T dp/g) exactly.
The former form (``"cam3"``: A_h lap_eta T, optionally CAM3 eq. 3.80) is not
mass-weighted: over terrain it created / destroyed column enthalpy (DCMIP
2012 2-0-0, 72x144: +0.17 W/m^2 corrected, -0.59 W/m^2 eta-surface).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy


@pytest.fixture(autouse=True)
def _fp64_policy():
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(prev)


_NLEV = 8
_DAY = 86400.0


def _coord(name, nlev=_NLEV):
    from legoesm.grids.vertical import (create_sigma_coordinate,
                                        standard_hybrid_levels)
    return (standard_hybrid_levels if name == "hybrid"
            else create_sigma_coordinate)(nlev)


def _dp(coord, p_s):
    from legoesm.grids.vertical import (HybridSigmaPressureCoordinate,
                                        dp_from_hybrid)
    if isinstance(coord, HybridSigmaPressureCoordinate):
        return dp_from_hybrid(coord, p_s)
    return p_s[..., None] * coord.dsigma


def _random_terrain_state(seed=0, n_lat=18, n_lon=36):
    """Random T(k) and a rough p_s (terrain-like, +-10 %)."""
    import jax.numpy as jnp
    from legoesm.grids.latlon import create_latlon_grid
    rng = np.random.default_rng(seed)
    grid = create_latlon_grid(n_lat, n_lon)
    T = jnp.asarray(250.0 + 20.0 * rng.standard_normal((n_lat, n_lon, _NLEV)))
    p_s = jnp.asarray(9.0e4 + 8.0e3 * rng.standard_normal((n_lat, n_lon)))
    return grid, T, p_s


def _weighted_sums(grid, coord, p_s, dT, T):
    import jax.numpy as jnp
    w = jnp.asarray(grid.area)[..., None] * _dp(coord, p_s)
    return (float(jnp.sum(w * dT)), float(jnp.sum(w * jnp.abs(dT))),
            float(jnp.sum(w * T * dT)))


@pytest.mark.parametrize("coord_name", ["hybrid", "sigma"])
@pytest.mark.parametrize("pressure_surfaces", [False, True])
def test_mass_flux_diffusion_conserves_column_enthalpy(coord_name,
                                                       pressure_surfaces):
    """sum(area * dp * dT/dt) = 0 to roundoff on random T and terrain p_s
    (measured |rel| ~1e-17); the CAM3 form fails it at ~3e-3 (non-vacuity)."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_mass_flux_T_diffusion)
    from legoesm.grids.operators_latlon_cgrid import laplacian_cgrid
    grid, T, p_s = _random_terrain_state()
    coord = _coord(coord_name)
    dT = latlon_mass_flux_T_diffusion(
        T, p_s, grid, coord, coord_name == "hybrid", 1.0e6,
        pressure_surfaces=pressure_surfaces)
    net, scale, _ = _weighted_sums(grid, coord, p_s, dT, T)
    assert scale > 0.0
    assert abs(net) / scale < 1e-13, net / scale
    old_net, old_scale, _ = _weighted_sums(
        grid, coord, p_s, 1.0e6 * laplacian_cgrid(T, grid), T)
    assert abs(old_net) / old_scale > 1e-4


@pytest.mark.parametrize("pressure_surfaces", [False, True])
def test_mass_flux_diffusion_conserves_per_level(pressure_surfaces):
    """No cancellation across levels: each level's area-weighted dp-sum is 0."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_mass_flux_T_diffusion)
    grid, T, p_s = _random_terrain_state(seed=3)
    coord = _coord("hybrid")
    dT = latlon_mass_flux_T_diffusion(T, p_s, grid, coord, True, 1.0e6,
                                      pressure_surfaces=pressure_surfaces)
    w = jnp.asarray(grid.area)[..., None] * _dp(coord, p_s)
    net = np.asarray(jnp.sum(w * dT, axis=(0, 1)))
    scale = np.asarray(jnp.sum(w * jnp.abs(dT), axis=(0, 1)))
    assert np.all(scale > 0.0)
    assert np.abs(net / scale).max() < 1e-13, net / scale


@pytest.mark.parametrize("pressure_surfaces", [False, True])
def test_mass_flux_face_weights_independent(pressure_surfaces):
    """Pin the face weights over terrain: fluxes rebuilt with explicit numpy
    face averages (lon: periodic 2-point mean; lat: 2-point mean, pole faces
    carry zero gradient) through the shared divergence."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_mass_flux_T_diffusion)
    from legoesm.grids.operators_latlon_cgrid import (
        divergence_cgrid, gradient_x_cgrid, gradient_y_cgrid)
    from legoesm.grids.vertical import cam_pi_B_dT_dp
    grid, T, p_s = _random_terrain_state(seed=4)
    coord = _coord("hybrid")
    A_h = 1.0e6
    dp = np.asarray(_dp(coord, p_s))

    def u_avg(f):            # face j between cells j-1 (wrapped) and j
        f = np.asarray(f)
        fu = 0.5 * (np.roll(f, 1, axis=1) + f)
        return np.concatenate([fu, fu[:, :1]], axis=1)

    def v_avg(f):            # interior faces; pole faces copy (inert: G=0)
        f = np.asarray(f)
        mid = 0.5 * (f[:-1] + f[1:])
        return np.concatenate([f[:1], mid, f[-1:]], axis=0)

    gx = np.asarray(gradient_x_cgrid(T, grid))
    gy = np.asarray(gradient_y_cgrid(T, grid))
    assert np.all(gy[0] == 0.0) and np.all(gy[-1] == 0.0)
    if pressure_surfaces:
        c = np.asarray(cam_pi_B_dT_dp(T, p_s, coord))
        lnp = jnp.log(p_s)[..., None]
        gx = gx - u_avg(c) * np.asarray(gradient_x_cgrid(lnp, grid))
        gy = gy - v_avg(c) * np.asarray(gradient_y_cgrid(lnp, grid))
    want = np.asarray(divergence_cgrid(
        jnp.asarray(A_h * u_avg(dp) * gx), jnp.asarray(A_h * v_avg(dp) * gy),
        grid)) / dp
    got = np.asarray(latlon_mass_flux_T_diffusion(
        T, p_s, grid, coord, True, A_h, pressure_surfaces=pressure_surfaces))
    np.testing.assert_allclose(got, want, rtol=1e-10,
                               atol=1e-12 * np.abs(want).max())


def test_mass_flux_diffusion_gradient_matches_fd():
    """Reverse-mode AD through the operator (T and p_s) vs central FD."""
    import jax
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_mass_flux_T_diffusion)
    grid, T, p_s = _random_terrain_state(seed=5, n_lat=8, n_lon=12)
    coord = _coord("hybrid")
    w = jnp.asarray(np.random.default_rng(6).standard_normal(T.shape))

    def loss(T_, ps_):
        return jnp.sum(w * latlon_mass_flux_T_diffusion(
            T_, ps_, grid, coord, True, 1.0e6, pressure_surfaces=True))

    gT, gps = jax.grad(loss, argnums=(0, 1))(T, p_s)
    for idx, g, which in (((3, 5, 4), gT, 0), ((4, 7), gps, 1)):
        h = 1e-3 if which == 0 else 1.0
        e = jnp.zeros(T.shape if which == 0 else p_s.shape).at[idx].set(h)
        args_p = (T + e, p_s) if which == 0 else (T, p_s + e)
        args_m = (T - e, p_s) if which == 0 else (T, p_s - e)
        fd = (loss(*args_p) - loss(*args_m)) / (2 * h)
        assert float(g[idx]) != 0.0
        assert float(g[idx]) == pytest.approx(float(fd), rel=1e-6)


@pytest.mark.parametrize("coord_name", ["hybrid", "sigma"])
def test_eta_surface_mass_flux_diffusion_dissipates_variance(coord_name):
    """Eta-surface flux form: sum(dp T dT) = -sum(dp_face A_h |grad T|^2)."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_mass_flux_T_diffusion)
    grid, T, p_s = _random_terrain_state(seed=1)
    coord = _coord(coord_name)
    dT = latlon_mass_flux_T_diffusion(T, p_s, grid, coord,
                                      coord_name == "hybrid", 1.0e6,
                                      pressure_surfaces=False)
    _, _, var = _weighted_sums(grid, coord, p_s, dT, T)
    assert var < 0.0


def test_uniform_surface_pressure_is_the_laplacian():
    """Uniform p_s: dp_face = dp per level, so the flux form is A_h lap T."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_mass_flux_T_diffusion)
    from legoesm.grids.operators_latlon_cgrid import laplacian_cgrid
    grid, T, _ = _random_terrain_state(seed=2)
    p_s = jnp.full(T.shape[:2], 1.0e5)
    for ps_corr in (False, True):
        got = latlon_mass_flux_T_diffusion(T, p_s, grid, _coord("hybrid"),
                                           True, 1.0e6,
                                           pressure_surfaces=ps_corr)
        want = 1.0e6 * laplacian_cgrid(T, grid)
        np.testing.assert_allclose(np.asarray(got), np.asarray(want),
                                   rtol=1e-10,
                                   atol=1e-12 * float(jnp.abs(want).max()))


def _tendency_dT(cfg, coord, grid, st):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        cgrid_latlon_pe_tendencies)
    return np.asarray(cgrid_latlon_pe_tendencies(
        st, grid, coord, cfg, vertical_form="legacy")[2])


@pytest.mark.parametrize("pressure_surfaces", [False, True])
def test_default_config_wires_the_mass_flux_form(pressure_surfaces):
    """The default config's A_h T tendency (stratified rest over terrain) IS
    the mass-flux operator, and differs from the CAM3 form."""
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, hydrostatic_to_cgrid,
        latlon_mass_flux_T_diffusion)
    from legoesm.atmosphere.idealized.dcmip2012.rest_state_topography import (
        lapse_rate_state_topography_init_latlon)
    assert CGridLatLonPrimitiveEquationConfig().A_h_T_form == "mass_flux"
    grid = create_latlon_grid(18, 36)
    coord = _coord("hybrid", 12)
    st = hydrostatic_to_cgrid(
        lapse_rate_state_topography_init_latlon(grid, coord), grid)
    A_h = 1.0e6
    mk = CGridLatLonPrimitiveEquationConfig
    base = _tendency_dT(mk(A_h=0.0), coord, grid, st)
    new = _tendency_dT(mk(A_h=A_h, A_h_pressure_surfaces=pressure_surfaces),
                       coord, grid, st)
    cam3 = _tendency_dT(mk(A_h=A_h, A_h_pressure_surfaces=pressure_surfaces,
                           A_h_T_form="cam3"), coord, grid, st)
    want = np.asarray(latlon_mass_flux_T_diffusion(
        st.T, st.p_s, grid, coord, True, A_h,
        pressure_surfaces=pressure_surfaces))
    np.testing.assert_allclose(new - base, want, rtol=1e-9,
                               atol=1e-12 * np.abs(want).max())
    assert np.abs(cam3 - new).max() > 1e-3 * np.abs(want).max()


@pytest.mark.parametrize("A_h", [0.0, 1.0e6])
def test_unknown_form_refused(A_h):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, hydrostatic_to_cgrid)
    from legoesm.atmosphere.idealized.dcmip2012.rest_state_topography import (
        lapse_rate_state_topography_init_latlon)
    grid = create_latlon_grid(18, 36)
    coord = _coord("hybrid", 12)
    st = hydrostatic_to_cgrid(
        lapse_rate_state_topography_init_latlon(grid, coord), grid)
    with pytest.raises(ValueError, match="A_h_T_form"):
        _tendency_dT(CGridLatLonPrimitiveEquationConfig(
            A_h=A_h, A_h_T_form="flux"), coord, grid, st)


@pytest.mark.parametrize("coord_name", ["hybrid", "sigma"])
def test_rest_over_terrain_pressure_surface_flux_form(coord_name):
    """DCMIP 2012 2-0-0 at rest, 36x72 L20, the matrix A_h: the flux form with
    the pressure-surface gradient keeps the interior-level spurious heating
    small (measured 0.66 hybrid / 2.2 sigma K/day; CAM3 form 3.4 / 3.3; the
    eta-surface gradient ~160 K/day).  The bottom level keeps CAM's one-sided
    end coefficient (measured 88 / 79 K/day vs CAM3 form 74 / 74)."""
    from legoesm import constants
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, hydrostatic_to_cgrid)
    from legoesm.atmosphere.idealized.dcmip2012.rest_state_topography import (
        lapse_rate_state_topography_init_latlon)
    n_lat, nlev = 36, 20
    A_h = (0.1 * math.sqrt(constants.R_d * 300.0) * math.pi
           * constants.R_earth / n_lat)
    grid = create_latlon_grid(n_lat, 2 * n_lat)
    coord = _coord(coord_name, nlev)
    st = hydrostatic_to_cgrid(
        lapse_rate_state_topography_init_latlon(grid, coord), grid)
    mk = CGridLatLonPrimitiveEquationConfig
    corr = np.abs(_tendency_dT(mk(A_h=A_h, A_h_pressure_surfaces=True),
                               coord, grid, st)).max(axis=(0, 1)) * _DAY
    eta = np.abs(_tendency_dT(mk(A_h=A_h), coord, grid, st)).max(
        axis=(0, 1)) * _DAY
    assert corr[1:-1].max() < 5.0, corr
    assert eta[1:-1].max() > 20.0 * corr[1:-1].max()
    assert corr[-1] < 0.7 * eta[-1]
    # Bottom level pinned at its measured value (KNOWN DIFFERENCE vs the CAM3
    # form's 73.5 / 74.3 K/day): a change of the end treatment re-measures.
    bottom = {"hybrid": 87.97, "sigma": 79.23}[coord_name]
    assert corr[-1] == pytest.approx(bottom, rel=0.02), corr[-1]


def test_driver_builds_the_mass_flux_form():
    """The production factory leaves the default (no driver override)."""
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=24, nlev=_NLEV),
        dycore=DycoreConfig(model_type="hydrostatic",
                            discretization="latlon_cgrid",
                            energy_fixer=False, dt=300.0))
    grid = create_grid(cfg.grid.grid_type, cfg.grid.resolution)
    dyn = create_atmosphere_dycore(cfg, grid, create_sigma_coordinate(_NLEV))
    assert dyn.config.A_h_T_form == "mass_flux"
