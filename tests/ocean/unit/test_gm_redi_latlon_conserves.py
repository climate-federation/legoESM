"""Lat-lon GM/Redi: heat and salt content survive topography, partial cells and a moving surface."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.halo_latlon import meridional_periodicity
from legoesm.grids.latlon import create_beta_plane_cgrid_geometry, create_latlon_grid
from legoesm.ocean.dynamics.latlon_cgrid_operators import compute_face_masks
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
from legoesm.ocean.physics.combined import OceanPhysicsConfig
from legoesm.ocean.physics.convection.config import OceanConvectionConfig
from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig, LateralMixingConfig
from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
    gm_redi_tracer_tendency_latlon)
from legoesm.ocean.physics.surface_forcing.config import SurfaceForcingConfig
from legoesm.ocean.physics.vertical_mixing.config import VerticalMixingConfig
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.vertical import (
    compute_layer_thickness, create_ocean_z_star, create_partial_cell_coordinate)

jax.config.update("jax_enable_x64", True)
SCHEMES = ("centered", "triads")
FILL = {"T": 0.0, "S": 0.0}  # what a restart may hold below the sea floor


@pytest.fixture(autouse=True)
def fp64():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(previous)


def _ocean(stepped, depth_on_land=False):
    """Closed basin with an island, tilted stratification and a sloping surface."""
    n_lat, n_lon, nlev = 8, 12, 6
    grid = create_latlon_grid(n_lat, n_lon)
    zc = create_ocean_z_star(n_levels=nlev, H_max=3000.0, dz_surface=100.0, dz_deep=900.0)
    rng = np.random.default_rng(3)
    wet = np.ones((n_lat, n_lon))
    wet[0] = wet[-1] = 0.0
    wet[3:5, 5] = 0.0
    depth = rng.uniform(400.0, 3000.0, wet.shape) if stepped else np.full(wet.shape, 3000.0)
    if stepped:
        zc = create_partial_cell_coordinate(
            zc, jnp.asarray(depth if depth_on_land else depth * wet))
    active = (np.asarray(zc.is_active) if stepped else True) & (wet[..., None] > 0)
    y, x = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing="ij")
    level = np.arange(nlev)
    T = 20.0 - 3.0 * level + (0.4 * y + 0.2 * np.sin(x))[..., None] + 0.05 * rng.random((n_lat, n_lon, nlev))
    S = 34.0 + 0.1 * level + (0.05 * y)[..., None] + 0.02 * rng.random((n_lat, n_lon, nlev))
    eta = jnp.asarray(0.5 * np.cos(2 * np.pi * x / n_lon) * wet)
    return grid, zc, jnp.asarray(wet), jnp.asarray(depth), eta, active, {
        "T": jnp.where(active, T, FILL["T"]), "S": jnp.where(active, S, FILL["S"])}


def _content_rate(tendency, h, grid, wet):
    flux = np.asarray(tendency * h) * np.asarray(grid.area * wet)[..., None]
    assert np.abs(flux).max() > 0
    return flux.sum() / np.abs(flux).sum()


@pytest.mark.parametrize("kappa_gm, kappa_redi", [(800.0, 800.0), (800.0, 300.0)])
@pytest.mark.parametrize("complement", [False, True])
@pytest.mark.parametrize("stepped", [True, False], ids=["stepped", "flat"])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_tendency_conserves_content(scheme, stepped, complement, kappa_gm, kappa_redi):
    grid, zc, wet, depth, eta, active, tr = _ocean(stepped)
    u_mask, v_mask = compute_face_masks(wet, grid)
    cfg = GMRediConfig(kappa_GM=kappa_gm, kappa_Redi=kappa_redi, slope_scheme=scheme,
                       surface_complement=complement)

    def rate(**kw):
        return gm_redi_tracer_tendency_latlon(
            tr["T"], tr["S"], eta, depth, grid, zc, cfg, mask=wet, u_mask=u_mask, v_mask=v_mask, **kw)

    live = compute_layer_thickness(eta, depth, zc)
    other = compute_layer_thickness(0.7 * eta, depth, zc)
    for h, kw in ((live, {}), (other, {"layer_thickness": other})):
        for d in rate(**kw):
            assert np.isfinite(np.asarray(d)).all()
            assert abs(_content_rate(d * active, h, grid, wet)) < 1e-12


@pytest.mark.parametrize("positions", ["mode_b", "nemo_native"])
@pytest.mark.parametrize("stepped", [True, False], ids=["stepped", "flat"])
def test_nemo_operator_conserves_content(stepped, positions):
    """traldf_iso over partial bottom cells: its default thickness is the full layer's."""
    grid, zc, wet, depth, eta, active, tr = _ocean(stepped)
    u_mask, v_mask = compute_face_masks(wet, grid)
    cfg = GMRediConfig(kappa_GM=800.0, kappa_Redi=300.0, slope_scheme="nemo_iso_lap", slope_positions=positions)
    other = compute_layer_thickness(0.7 * eta, depth, zc)
    for h, kw in ((compute_layer_thickness(eta, depth, zc), {}), (other, {"layer_thickness": other}))[:1 + stepped]:
        for d in gm_redi_tracer_tendency_latlon(
                tr["T"], tr["S"], eta, depth, grid, zc, cfg, mask=wet, u_mask=u_mask, v_mask=v_mask, **kw):
            assert np.isfinite(np.asarray(d)).all()
            assert abs(_content_rate(d * active, h, grid, wet)) < 1e-12


def test_centred_flux_through_a_meridional_wrap():
    """The first and the last v-row are one face: same flux, same thickness."""
    _, zc, _, depth, _, _, tr = _ocean(False)
    grid = create_beta_plane_cgrid_geometry(
        n_lat=depth.shape[0], n_lon=depth.shape[1], dx_m=1.0e5, f0=1.0e-4, beta=0.0,
        cartesian_pseudo_lat=True)
    wet = jnp.ones(depth.shape)
    eta = jnp.asarray(np.random.default_rng(5).uniform(-0.5, 0.5, depth.shape))
    cfg = GMRediConfig(kappa_GM=800.0, kappa_Redi=300.0, slope_scheme="centered")
    T, S = (jnp.where(tr[n] == 0.0, 10.0 if n == "T" else 34.0, tr[n]) for n in ("T", "S"))
    with meridional_periodicity(True):
        u_mask, v_mask = compute_face_masks(wet, grid)
        dT, dS = gm_redi_tracer_tendency_latlon(
            T, S, eta, depth, grid, zc, cfg, mask=wet, u_mask=u_mask, v_mask=v_mask)
    assert float(v_mask[0].min()) == 1.0
    h = compute_layer_thickness(eta, depth, zc)
    for d in (dT, dS):
        assert abs(_content_rate(d, h, grid, wet)) < 1e-12


@pytest.mark.parametrize("depth_on_land", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_values_below_the_sea_floor_do_not_matter(scheme, depth_on_land):
    grid, zc, wet, depth, eta, active, tr = _ocean(True, depth_on_land)
    u_mask, v_mask = compute_face_masks(wet, grid)
    cfg = GMRediConfig(kappa_GM=800.0, kappa_Redi=300.0, slope_scheme=scheme)

    def rate(T_fill, S_fill):
        return gm_redi_tracer_tendency_latlon(
            jnp.where(active, tr["T"], T_fill), jnp.where(active, tr["S"], S_fill), eta, depth,
            grid, zc, cfg, mask=wet, u_mask=u_mask, v_mask=v_mask)

    for a, b in zip(rate(0.0, 0.0), rate(30.0, 40.0), strict=True):
        a, b = np.asarray(a * active), np.asarray(b * active)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * np.abs(a).max())


@pytest.mark.parametrize("scheme", SCHEMES)
def test_gradient_is_finite_over_topography(scheme):
    grid, zc, wet, depth, eta, active, tr = _ocean(True)
    u_mask, v_mask = compute_face_masks(wet, grid)
    cfg = GMRediConfig(kappa_GM=800.0, kappa_Redi=300.0, slope_scheme=scheme)

    def loss(T, eta):
        dT, _ = gm_redi_tracer_tendency_latlon(
            T, tr["S"], eta, depth, grid, zc, cfg, mask=wet, u_mask=u_mask, v_mask=v_mask)
        return jnp.sum((dT * active) ** 2)

    for g in jax.grad(loss, argnums=(0, 1))(tr["T"], eta):
        assert np.isfinite(np.asarray(g)).all() and np.abs(np.asarray(g)).max() > 0


LANES = {
    "forward_euler": {},
    "leapfrog": dict(coriolis_scheme="explicit_ab2", vorticity_scheme="een_total",
                     tracer_combine="thickness_weighted", asselin_gamma=0.0),
}
# The staged NEMO lane takes the thickness mean of the step; it has no in-operator bolus.
LANES["rk3_ws"] = dict(
    momentum_time_integrator="rk3_ws", tracer_time_integrator="rk3_ws", tracer_advection="fct2",
    momentum_advection="flux_form", momentum_flux_scheme="none", vertical_momentum_scheme="none",
    barotropic_solver="explicit_substep", barotropic_slow_forcing_depth_evaluation="min_rule_live",
    barotropic_face_depth="nemo_ssh_avg", surface_stress_implicit=True, implicit_vertical_mixing=False)
LANES["nemo_mlf"] = dict(LANES["leapfrog"], zdf_implicit_solver_evaluation="nemo_literal")


@pytest.mark.parametrize("lane", LANES)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_model_step_conserves_content(scheme, lane):
    """The model adds the tendency at the thickness the operator divided by."""
    grid, zc, wet, depth, eta, active, tr = _ocean(True)
    state = rest_state_latlon_cgrid_ocean(grid, zc, land_mask_override=wet, H_bathy_override=depth)
    state = state._replace(eta=state.eta.replace(data=eta), T=state.T.replace(data=tr["T"]),
                           S=state.S.replace(data=tr["S"]))
    none = OceanPhysicsConfig(
        vertical_mixing=VerticalMixingConfig(scheme="none"), lateral_mixing=LateralMixingConfig(scheme="none"),
        convection=OceanConvectionConfig(scheme="none"), surface_forcing=SurfaceForcingConfig(scheme="none"),
        shortwave_penetration=None)
    cfg = LatLonCGridOceanConfig.from_flat(
        K_h=0.0, K_v=0.0, use_conservation_fixer=False, enable_runtime_checks=False, physics=none,
        outer_integrator="forward_euler" if lane == "rk3_ws" else lane,
        gm_redi=GMRediConfig(kappa_GM=0.0 if lane == "rk3_ws" else 800.0, kappa_Redi=300.0, slope_scheme=scheme),
        **LANES[lane])
    m = LatLonCGridOceanModel(grid, zc, cfg)

    def content(s):
        h = compute_layer_thickness(s.eta.data, s.H_bathy.data, zc, min_water_column_m=cfg.min_water_column_m)
        a = np.asarray(grid.area * wet)[..., None]
        return np.array([np.sum(np.asarray(x.data * h) * a) for x in (s.T, s.S)] + [np.sum(np.asarray(h) * a)])

    new = state
    for _ in range(3):
        new = m.step(new, 300.0)
    assert np.abs(np.asarray(new.eta.data - state.eta.data)).max() > 1e-4
    np.testing.assert_allclose(content(new), content(state), rtol=1e-13)
